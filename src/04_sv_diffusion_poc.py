#!/usr/bin/env python3
"""
第 3B 阶段，验证空间可变潜变量扩散的实际多步去噪流程。
在预训练的 Ballé 超先验潜空间中，训练轻量级的空间可变条件潜变量扩散去噪器（采用 EDM 方案）。
训练数据来自 20 张 Kodak 图像，并通过裁剪进行数据增强。
在严格留出的 4 张 Kodak 图像上评估随位置变化的多步反向去噪，
并将各方法的码率匹配到相同的低码率（约 0.10–0.22 bpp）。

对比方案
  1. 直接使用 g_s 解码（无扩散）
  2. 均匀噪声调度 + 扩散去噪（基线）
  3. 反向注水调度（Delta ~ sigma_e^-0.5）+ 空间可变扩散
  4. 纹理幻觉调度（Delta ~ sigma_e^+0.5）+ 空间可变扩散
  5. 互信息均衡调度（Delta ~ sigma_e^+1.0）+ 空间可变扩散
"""
import json
import math
import time
from pathlib import Path

import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from compressai.zoo import bmshj2018_hyperprior

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KODAK_DIR = PROJECT_ROOT / "data" / "kodak"
OUT_FIG = PROJECT_ROOT / "outputs" / "figures"
OUT_RES = PROJECT_ROOT / "outputs" / "results"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_RES.mkdir(parents=True, exist_ok=True)

TEST_IMAGES = {"kodim04.png", "kodim05.png", "kodim15.png", "kodim23.png"}


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def pad_to_multiple(x: torch.Tensor, p: int = 64):
    _, _, h, w = x.shape
    pad_h = (p - h % p) % p
    pad_w = (p - w % p) % p
    if pad_h == 0 and pad_w == 0:
        return x
    return F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")


def compute_discrete_entropy_map(sigma: torch.Tensor, max_k: int = 20) -> torch.Tensor:
    sigma = sigma.clamp(min=1e-4)
    high_mask = sigma > 6.0
    h_approx = 0.5 * torch.log2(2.0 * math.pi * math.e * (sigma ** 2))
    ks = torch.arange(-max_k, max_k + 1, device=sigma.device, dtype=sigma.dtype)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    s_exp = sigma.unsqueeze(-1)
    upper = 0.5 * (1.0 + torch.erf((ks + 0.5) * inv_sqrt2 / s_exp))
    lower = 0.5 * (1.0 + torch.erf((ks - 0.5) * inv_sqrt2 / s_exp))
    probs = (upper - lower).clamp(min=1e-12)
    h_exact = -(probs * torch.log2(probs)).sum(dim=-1)
    return torch.where(high_mask, h_approx, h_exact).sum(dim=1, keepdim=True)


def exact_scaled_rate_bpp(y: torch.Tensor, scales: torch.Tensor, delta: torch.Tensor, num_pixels: int):
    delta = delta.clamp(min=0.15, max=20.0)
    scales = scales.clamp(min=0.11)
    q = torch.round(y / delta)
    y_hat = q * delta
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    eff_sigma = scales / delta
    upper = 0.5 * (1.0 + torch.erf((q + 0.5) * inv_sqrt2 / eff_sigma))
    lower = 0.5 * (1.0 + torch.erf((q - 0.5) * inv_sqrt2 / eff_sigma))
    probs = (upper - lower).clamp(min=1e-12)
    bpp_y = (-torch.log2(probs).sum()) / num_pixels
    return y_hat, float(bpp_y.item())


class SpatialNoiseEmbed(nn.Module):
    """对空间可变的对数噪声图 sigma_d(h, w) 逐像素生成傅里叶嵌入。"""
    def __init__(self, dim: int = 32):
        super().__init__()
        freqs = torch.exp(torch.linspace(0.0, math.log(16.0), dim // 2))
        self.register_buffer("freqs", freqs.view(1, -1, 1, 1))

    def forward(self, log_sigma: torch.Tensor) -> torch.Tensor:
        # log_sigma 的形状为 (B, 1, H, W)
        args = log_sigma * self.freqs
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResBlock2D(nn.Module):
    def __init__(self, ch: int, cond_ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(16, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.cond_proj = nn.Conv2d(cond_ch, ch * 2, 1)  # 通过空间 FiLM 对每个像素位置进行缩放和平移
        self.norm2 = nn.GroupNorm(16, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.cond_proj(cond).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + gamma) + beta
        h = self.conv2(F.silu(h))
        return x + h


class SpatiallyVaryingLatentDenoiser(nn.Module):
    """
    采用 EDM 预条件的轻量级潜变量去噪器，以噪声图和超先验尺度作为条件，
    并通过逐像素 FiLM 注入噪声图条件。
    """
    def __init__(self, latent_ch: int = 192, hidden_ch: int = 256, num_blocks: int = 6):
        super().__init__()
        self.noise_embed = SpatialNoiseEmbed(32)
        self.cond_net = nn.Sequential(
            nn.Conv2d(32 + latent_ch, 128, 1),
            nn.SiLU(),
            nn.Conv2d(128, 128, 1),
        )
        self.in_conv = nn.Conv2d(latent_ch, hidden_ch, 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock2D(hidden_ch, 128) for _ in range(num_blocks)])
        self.out_norm = nn.GroupNorm(16, hidden_ch)
        self.out_conv = nn.Conv2d(hidden_ch, latent_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, y_noisy: torch.Tensor, sigma_d: torch.Tensor, scales_e: torch.Tensor) -> torch.Tensor:
        """
        y_noisy 为带噪潜变量，形状为 (B, C, H, W)。
        sigma_d 为随空间位置变化的噪声标准差（>= 0），形状为 (B, 1, H, W)。
        scales_e 为超先验预测的标准差，形状为 (B, C, H, W)。
        通过 EDM 的跳跃连接预条件返回预测的干净潜变量 y0_hat。
        """
        sigma_data = 1.5
        c_skip = (sigma_data ** 2) / (sigma_d ** 2 + sigma_data ** 2)
        c_out = (sigma_d * sigma_data) / torch.sqrt(sigma_d ** 2 + sigma_data ** 2)
        c_in = 1.0 / torch.sqrt(sigma_d ** 2 + sigma_data ** 2)

        log_s = torch.log(sigma_d.clamp(min=1e-3))
        cond = self.cond_net(torch.cat([self.noise_embed(log_s), torch.log(scales_e.clamp(min=0.11))], dim=1))

        h = self.in_conv(y_noisy * c_in)
        for blk in self.blocks:
            h = blk(h, cond)
        f_out = self.out_conv(F.silu(self.out_norm(h)))
        return c_skip * y_noisy + c_out * f_out


def sample_spatial_noise_map(sigma_rms: torch.Tensor, device) -> torch.Tensor:
    """
    训练时采样多种空间噪声图 sigma_d(h, w)。
      - 33% 采用空间均匀噪声尺度
      - 33% 采用平滑随机空间场
      - 34% 与超先验 sigma_rms 呈幂律关系（指数可正可负）
    """
    b, _, h, w = sigma_rms.shape
    out = torch.empty((b, 1, h, w), device=device)
    for i in range(b):
        mode = i % 3
        base = math.exp(np.random.uniform(math.log(0.15), math.log(2.5)))
        if mode == 0:
            out[i] = base
        elif mode == 1:
            low_res = torch.randn((1, 1, max(2, h // 4), max(2, w // 4)), device=device)
            field = F.interpolate(low_res, size=(h, w), mode="bilinear", align_corners=False)
            out[i] = (base * torch.exp(0.6 * field.clamp(-2.0, 2.0))).clamp(0.05, 4.0)
        else:
            alpha = np.random.uniform(-1.0, 1.0)
            s_norm = (sigma_rms[i:i+1] / sigma_rms[i:i+1].mean()).clamp(0.15, 6.0)
            out[i] = (base * (s_norm ** alpha)).clamp(0.05, 4.0)
    return out


@torch.no_grad()
def sv_ddim_denoise(denoiser, y_init: torch.Tensor, sigma_init: torch.Tensor, scales_e: torch.Tensor, steps: int = 8):
    """
    对空间可变的 EDM/DDIM 确定性反向常微分方程进行欧拉积分，将 sigma_init(h,w) 降至 0。
    每个空间单元都从各自的初始噪声尺度 sigma_init(h,w) 逐步降至 0。
    """
    y = y_init.clone()
    # 调度比例 tau 从 1.0 逐步降至 0.0
    taus = torch.linspace(1.0, 0.0, steps + 1, device=y.device)
    for k in range(steps):
        s_cur = sigma_init * taus[k]
        s_next = sigma_init * taus[k + 1]
        y0_hat = denoiser(y, s_cur.clamp(min=1e-3), scales_e)
        # 概率流常微分方程的欧拉步进公式为 dy/dsigma = (y - y0_hat) / sigma
        d_cur = (y - y0_hat) / s_cur.clamp(min=1e-4)
        y = y + (s_next - s_cur) * d_cur
    return y


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = get_device()
    print(f"=== Stage 3B: Spatially-Varying Latent Diffusion PoC (device={device}) ===")

    codec = bmshj2018_hyperprior(quality=2, pretrained=True).to(device).eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    # 提取 20 张训练图像和 4 张独立测试图像的干净潜变量
    train_latents = []
    test_items = []
    with torch.no_grad():
        for path in sorted(KODAK_DIR.glob("*.png")):
            img = Image.open(path).convert("RGB")
            x = to_tensor(img).unsqueeze(0).to(device)
            _, _, h, w = x.shape
            x_pad = pad_to_multiple(x, 64)
            y = codec.g_a(x_pad)
            z_hat = torch.round(codec.h_a(torch.abs(y)))
            scales = codec.h_s(z_hat).clamp(min=0.11)
            sigma_rms = torch.sqrt((scales ** 2).mean(dim=1, keepdim=True))
            H_map = compute_discrete_entropy_map(scales)
            _, z_lik = codec.entropy_bottleneck(z_hat, training=False)
            bpp_z = float((-torch.log2(z_lik.clamp(min=1e-12)).sum() / (h * w)).item())

            item = {
                "name": path.name,
                "x": x,
                "h": h,
                "w": w,
                "num_pixels": h * w,
                "y": y,
                "scales": scales,
                "sigma_rms": sigma_rms,
                "H_map": H_map,
                "bpp_z": bpp_z,
            }
            if path.name in TEST_IMAGES:
                test_items.append(item)
            else:
                train_latents.append((y.squeeze(0), scales.squeeze(0), (H_map + 1.0).squeeze(0)))

    print(f"Split: {len(train_latents)} train Kodak images | {len(test_items)} held-out test images ({sorted(TEST_IMAGES)})")

    # 用随机裁剪的 16×16 潜变量块训练空间可变潜变量去噪器（在 M4 上使用 MPS 约需 2 分钟）
    denoiser = SpatiallyVaryingLatentDenoiser(latent_ch=192, hidden_ch=256, num_blocks=6).to(device)
    opt = torch.optim.AdamW(denoiser.parameters(), lr=3e-4, weight_decay=1e-4)
    total_steps = 900
    batch_size = 16
    crop = 16
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

    t0 = time.perf_counter()
    denoiser.train()
    for step in range(1, total_steps + 1):
        ys, ss, srms = [], [], []
        for _ in range(batch_size):
            y_full, sc_full, sr_full = train_latents[np.random.randint(len(train_latents))]
            _, lh, lw = y_full.shape
            top = np.random.randint(0, lh - crop + 1)
            left = np.random.randint(0, lw - crop + 1)
            yc = y_full[:, top:top+crop, left:left+crop]
            sc = sc_full[:, top:top+crop, left:left+crop]
            sr = sr_full[:, top:top+crop, left:left+crop]
            if np.random.rand() < 0.5:
                yc, sc, sr = yc.flip(-1), sc.flip(-1), sr.flip(-1)
            if np.random.rand() < 0.5:
                yc, sc, sr = yc.flip(-2), sc.flip(-2), sr.flip(-2)
            ys.append(yc)
            ss.append(sc)
            srms.append(sr)
        y0 = torch.stack(ys)
        scales_b = torch.stack(ss)
        srms_b = torch.stack(srms)

        sigma_d = sample_spatial_noise_map(srms_b, device)
        # 交替使用高斯噪声和模拟量化误差的均匀噪声，各占训练步数的 50%（参考 Relic 2025）
        if step % 2 == 0:
            eps = torch.randn_like(y0)
        else:
            eps = torch.empty_like(y0).uniform_(-math.sqrt(3.0), math.sqrt(3.0))  # 采样方差为 1 的均匀噪声
        y_noisy = y0 + sigma_d * eps

        y0_hat = denoiser(y_noisy, sigma_d, scales_b)
        # 采用 EDM 的信噪比平衡损失权重
        weight = (sigma_d ** 2 + 1.5 ** 2) / ((sigma_d * 1.5) ** 2 + 1e-4)
        loss = (weight.clamp(max=10.0) * (y0_hat - y0) ** 2).mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0)
        opt.step()
        scheduler.step()

        if step % 150 == 0 or step == 1:
            print(f"  [Train {step:4d}/{total_steps}] loss={loss.item():.4f} | elapsed={time.perf_counter()-t0:.1f}s")

    # 在 4 张独立测试图像上，以匹配的目标低码率进行评估
    denoiser.eval()
    target_bpps = [0.09, 0.14, 0.20, 0.28]
    methods = [
        ("Direct g_s (Uniform, No-Diff)", "H", 0.0, False),
        ("SV-Diff Uniform (Baseline)", "H", 0.0, True),
        ("SV-Diff H_i-RevWF (a=-0.35)", "H", -0.35, True),
        ("SV-Diff H_i-Drop (a=+0.30)", "H", +0.30, True),
        ("SV-Diff Sigma-Drop (a=+0.35)", "sigma", +0.35, True),
        ("SV-Diff MI-Equalized (a=+1.0)", "sigma", +1.00, True),
    ]

    eval_results = {}
    print("\n--- Held-Out Test Evaluation (4 unseen Kodak images, matched exact bpp) ---")
    for m_name, feat_key, alpha, use_diff in methods:
        curve = []
        for tbpp in target_bpps:
            bpps, psnrs, lps = [], [], []
            for item in test_items:
                y, scales = item["y"], item["scales"]
                feat = item["sigma_rms"] if feat_key == "sigma" else (item["H_map"] + 1.0)
                s_norm = (feat / feat.mean()).clamp(0.15, 6.0)
                # 对全局标量 c 进行二分搜索，使精确总码率匹配目标 tbpp
                lo, hi = 0.25, 16.0
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    delta = (mid * (s_norm ** alpha)).clamp(0.15, 20.0)
                    _, by = exact_scaled_rate_bpp(y, scales, delta, item["num_pixels"])
                    if (by + item["bpp_z"]) > tbpp:
                        lo = mid
                    else:
                        hi = mid
                c_opt = 0.5 * (lo + hi)
                delta = (c_opt * (s_norm ** alpha)).clamp(0.15, 20.0)
                y_q, by = exact_scaled_rate_bpp(y, scales, delta, item["num_pixels"])

                with torch.no_grad():
                    if use_diff:
                        # 将量化步长 Delta 换算为等效噪声标准差 Delta / sqrt(12)
                        sigma_init = delta / math.sqrt(12.0)
                        y_rec = sv_ddim_denoise(denoiser, y_q, sigma_init, scales, steps=8)
                    else:
                        y_rec = y_q
                    x_hat = codec.g_s(y_rec)[:, :, :item["h"], :item["w"]].clamp(0, 1)
                    mse = F.mse_loss(item["x"], x_hat).item()
                    psnr = -10.0 * math.log10(max(mse, 1e-12))
                    lp = lpips_fn(item["x"] * 2 - 1, x_hat * 2 - 1).item()

                bpps.append(by + item["bpp_z"])
                psnrs.append(psnr)
                lps.append(lp)
            curve.append({
                "target_bpp": tbpp,
                "bpp": float(np.mean(bpps)),
                "psnr": float(np.mean(psnrs)),
                "lpips": float(np.mean(lps)),
            })
        eval_results[m_name] = curve
        p0, p1 = curve[0], curve[2]
        print(
            f"[{m_name:32s}] @0.09bpp: PSNR={p0['psnr']:.2f}, LPIPS={p0['lpips']:.4f} | "
            f"@0.20bpp: PSNR={p1['psnr']:.2f}, LPIPS={p1['lpips']:.4f}"
        )

    # 绘制空间可变扩散的率失真与率感知曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for m_name, curve in eval_results.items():
        bpps = [p["bpp"] for p in curve]
        psnrs = [p["psnr"] for p in curve]
        lps = [p["lpips"] for p in curve]
        ls = ":" if "No-Diff" in m_name else "-"
        lw = 2.4 if "Uniform (a=0.0)" in m_name else 1.8
        ax1.plot(bpps, psnrs, marker="o", ls=ls, lw=lw, label=m_name)
        ax2.plot(bpps, lps, marker="o", ls=ls, lw=lw, label=m_name)

    ax1.set_xlabel("Exact Bitrate (bpp)")
    ax1.set_ylabel("PSNR (dB) ↑")
    ax1.set_title("Held-Out Kodak: Spatially-Varying Latent Diffusion (PSNR)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.set_xlabel("Exact Bitrate (bpp)")
    ax2.set_ylabel("LPIPS (Alex) ↓")
    ax2.set_title("Held-Out Kodak: Spatially-Varying Latent Diffusion (LPIPS)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    fig_path = OUT_FIG / "04_sv_diffusion_poc_rdp.png"
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved SV-Diffusion PoC figure -> {fig_path}")

    with open(OUT_RES / "04_sv_diffusion_poc.json", "w") as f:
        json.dump(eval_results, f, indent=2)


if __name__ == "__main__":
    main()
