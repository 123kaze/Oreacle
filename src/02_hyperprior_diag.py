#!/usr/bin/env python3
"""
第 2 阶段，在 Kodak 数据集上评估超先验基线并诊断空间统计特性。
- 评估 CompressAI 的预训练模型 bmshj2018-hyperprior（q=1,2,3）和 mbt2018-mean（q=1,3），
  通过实际算术编码测量码率（bpp），并计算 PSNR、MS-SSIM 和 LPIPS。
- 提取超先验标准差（sigma_e）、离散熵 H_i、实际码率 R_i
  和局部图像高频能量（Sobel 梯度与拉普拉斯方差）的空间分布图。
- 保存定量相关性统计结果和诊断热图。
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
import torch.nn.functional as F
from PIL import Image
from pytorch_msssim import ms_ssim
from scipy.stats import spearmanr
from torchvision.transforms.functional import to_tensor
from compressai.zoo import bmshj2018_hyperprior, mbt2018_mean

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KODAK_DIR = PROJECT_ROOT / "data" / "kodak"
OUT_FIG = PROJECT_ROOT / "outputs" / "figures"
OUT_RES = PROJECT_ROOT / "outputs" / "results"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_RES.mkdir(parents=True, exist_ok=True)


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
        return x, (0, 0)
    x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x_pad, (pad_h, pad_w)


def compute_psnr(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    mse = F.mse_loss(x, x_hat).item()
    return -10.0 * math.log10(max(mse, 1e-12))


def compute_discrete_gaussian_entropy(sigma: torch.Tensor, max_k: int = 24) -> torch.Tensor:
    """
    计算每个潜变量元素在 N(0, sigma^2) * U(-0.5, 0.5) 下的离散熵 H(Y_hat | sigma)。
    当 sigma 较大时使用尾部近似，以兼顾计算速度和精度。
    """
    sigma = sigma.clamp(min=1e-4)
    # 当 sigma > 6.0 时，高斯分布的微分熵 0.5 * log2(2*pi*e*sigma^2) 的近似误差小于 1e-4 比特
    high_mask = sigma > 6.0
    h_approx = 0.5 * torch.log2(2.0 * math.pi * math.e * (sigma ** 2))

    # 当 sigma 较小时，对 [-max_k, max_k] 内的整数 k 逐项求和
    ks = torch.arange(-max_k, max_k + 1, device=sigma.device, dtype=sigma.dtype)
    # 张量形状为 (*sigma.shape, 2*max_k+1)
    s_exp = sigma.unsqueeze(-1)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    upper = 0.5 * (1.0 + torch.erf((ks + 0.5) * inv_sqrt2 / s_exp))
    lower = 0.5 * (1.0 + torch.erf((ks - 0.5) * inv_sqrt2 / s_exp))
    probs = (upper - lower).clamp(min=1e-12)
    h_exact = -(probs * torch.log2(probs)).sum(dim=-1)

    return torch.where(high_mask, h_approx, h_exact)


def image_hf_maps(x: torch.Tensor, out_hw):
    """在潜变量网格上计算局部 Sobel 梯度幅值和局部拉普拉斯方差。"""
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(2, 3)
    lap_k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)

    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    grad_mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)

    lap = F.conv2d(gray, lap_k, padding=1)
    lap_energy = lap ** 2

    grad_ds = F.adaptive_avg_pool2d(grad_mag, out_hw).squeeze().cpu().numpy()
    lap_ds = F.adaptive_avg_pool2d(lap_energy, out_hw).squeeze().cpu().numpy()
    return grad_ds, lap_ds


@torch.no_grad()
def evaluate_codec(name: str, model, images, lpips_fn, device):
    model.eval()
    model.update(force=True)
    # CompressAI 的 C++ ANS 熵编码器在 CPU 上运行，神经网络的前向计算在 MPS/GPU 上运行
    model_cpu = model.to("cpu")

    records = []
    for path in images:
        img = Image.open(path).convert("RGB")
        x_orig = to_tensor(img).unsqueeze(0)
        _, _, h, w = x_orig.shape
        x_pad, _ = pad_to_multiple(x_orig, 64)

        t0 = time.perf_counter()
        out_enc = model_cpu.compress(x_pad)
        out_dec = model_cpu.decompress(out_enc["strings"], out_enc["shape"])
        elapsed = time.perf_counter() - t0

        x_hat = out_dec["x_hat"][:, :, :h, :w].clamp(0, 1)
        num_bits = sum(len(s[0]) for s in out_enc["strings"]) * 8
        bpp = num_bits / (h * w)
        psnr = compute_psnr(x_orig, x_hat)
        msssim = ms_ssim(x_orig, x_hat, data_range=1.0).item()

        # 在 MPS/GPU 上计算 LPIPS，其输入范围为 [-1, 1]
        lp = lpips_fn(x_orig.to(device) * 2 - 1, x_hat.to(device) * 2 - 1).item()
        records.append({
            "image": path.name,
            "bpp": bpp,
            "psnr": psnr,
            "ms_ssim": msssim,
            "lpips": lp,
            "time_s": elapsed,
        })

    summary = {
        "model": name,
        "bpp": float(np.mean([r["bpp"] for r in records])),
        "psnr": float(np.mean([r["psnr"] for r in records])),
        "ms_ssim": float(np.mean([r["ms_ssim"] for r in records])),
        "lpips": float(np.mean([r["lpips"] for r in records])),
        "avg_time_s": float(np.mean([r["time_s"] for r in records])),
        "per_image": records,
    }
    print(
        f"[{name:24s}] bpp={summary['bpp']:.4f} | PSNR={summary['psnr']:.2f} dB | "
        f"MS-SSIM={summary['ms_ssim']:.4f} | LPIPS={summary['lpips']:.4f} | t={summary['avg_time_s']:.2f}s"
    )
    return summary


@torch.no_grad()
def run_spatial_diagnostics(images, device):
    """提取超先验的空间统计量，并可视化有代表性的 Kodak 图像。"""
    model = bmshj2018_hyperprior(quality=2, pretrained=True).to(device).eval()

    corr_sigma_rate = []
    corr_sigma_grad = []
    corr_sigma_lap = []
    corr_H_rate = []
    corr_H_lap = []

    showcase_names = ["kodim01.png", "kodim04.png", "kodim05.png", "kodim23.png"]
    showcase_data = {}

    for path in images:
        img = Image.open(path).convert("RGB")
        x = to_tensor(img).unsqueeze(0).to(device)
        _, _, h, w = x.shape
        x_pad, _ = pad_to_multiple(x, 64)

        y = model.g_a(x_pad)
        z = model.h_a(torch.abs(y))
        z_hat = torch.round(z)
        scales_hat = model.h_s(z_hat).clamp(min=0.11)
        y_hat = torch.round(y)

        # 计算 N(0, sigma^2) * U(-0.5, 0.5) 模型下每个元素的精确码率
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        upper = 0.5 * (1.0 + torch.erf((y_hat + 0.5) * inv_sqrt2 / scales_hat))
        lower = 0.5 * (1.0 + torch.erf((y_hat - 0.5) * inv_sqrt2 / scales_hat))
        probs = (upper - lower).clamp(min=1e-12)
        rate_elem = -torch.log2(probs)

        # 计算每个元素的离散熵
        H_elem = compute_discrete_gaussian_entropy(scales_hat)

        # 生成空间分布图，在分辨率为原图 1/16 的潜变量网格上裁掉填充区域
        lh, lw = h // 16, w // 16
        sigma_rms = torch.sqrt((scales_hat[:, :, :lh, :lw] ** 2).mean(dim=1)).squeeze().cpu().numpy()
        H_map = H_elem[:, :, :lh, :lw].sum(dim=1).squeeze().cpu().numpy()
        R_map = rate_elem[:, :, :lh, :lw].sum(dim=1).squeeze().cpu().numpy()
        grad_map, lap_map = image_hf_maps(x, (lh, lw))

        corr_sigma_rate.append(spearmanr(sigma_rms.ravel(), R_map.ravel()).statistic)
        corr_sigma_grad.append(spearmanr(sigma_rms.ravel(), grad_map.ravel()).statistic)
        corr_sigma_lap.append(spearmanr(sigma_rms.ravel(), lap_map.ravel()).statistic)
        corr_H_rate.append(spearmanr(H_map.ravel(), R_map.ravel()).statistic)
        corr_H_lap.append(spearmanr(H_map.ravel(), lap_map.ravel()).statistic)

        if path.name in showcase_names:
            showcase_data[path.name] = {
                "img": np.asarray(img),
                "sigma": sigma_rms,
                "H": H_map,
                "R": R_map,
                "lap": np.log1p(lap_map * 100.0),
            }

    stats = {
        "spearman_sigma_vs_actual_rate": float(np.mean(corr_sigma_rate)),
        "spearman_H_vs_actual_rate": float(np.mean(corr_H_rate)),
        "spearman_sigma_vs_sobel_grad": float(np.mean(corr_sigma_grad)),
        "spearman_sigma_vs_laplacian_hf": float(np.mean(corr_sigma_lap)),
        "spearman_H_vs_laplacian_hf": float(np.mean(corr_H_lap)),
    }
    print("\n--- Hyperprior Spatial Correlation Stats (Kodak 24-img mean Spearman rho) ---")
    for k, v in stats.items():
        print(f"  {k:36s}: {v:+.4f}")

    # 绘制 4 行 5 列的诊断图
    fig, axes = plt.subplots(len(showcase_names), 5, figsize=(18, 12))
    col_titles = [
        "Original Image",
        r"Hyperprior $\bar{\sigma}_e$ (RMS)",
        r"Local Discrete Entropy $H_i$ (bits/cell)",
        r"Actual Transmitted Rate $R_i$ (bits/cell)",
        "High-Freq Texture Energy (log Lap²)",
    ]
    for row, name in enumerate(showcase_names):
        d = showcase_data[name]
        axes[row, 0].imshow(d["img"])
        axes[row, 0].set_ylabel(name, fontsize=11, fontweight="bold")
        for col, (key, cmap) in enumerate([("sigma", "inferno"), ("H", "magma"), ("R", "viridis"), ("lap", "cividis")], start=1):
            im = axes[row, col].imshow(d[key], cmap=cmap, interpolation="bilinear")
            plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.02)
        for col in range(5):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=11)

    plt.suptitle("Ballé Hyperprior (q=2): Spatial Std vs Entropy vs Rate vs High-Freq Texture", fontsize=14, y=0.995)
    plt.tight_layout()
    fig_path = OUT_FIG / "01_hyperprior_heatmaps.png"
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap panel -> {fig_path}")
    return stats


def main():
    device = get_device()
    print(f"Using device: {device}")
    images = sorted(KODAK_DIR.glob("*.png"))
    assert len(images) == 24, f"Expected 24 Kodak images, found {len(images)}"

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    benchmarks = []
    for q in [1, 2, 3]:
        m = bmshj2018_hyperprior(quality=q, pretrained=True)
        benchmarks.append(evaluate_codec(f"bmshj2018-hyper-q{q}", m, images, lpips_fn, device))
    for q in [1, 3]:
        m = mbt2018_mean(quality=q, pretrained=True)
        benchmarks.append(evaluate_codec(f"mbt2018-mean-q{q}", m, images, lpips_fn, device))

    spatial_stats = run_spatial_diagnostics(images, device)

    out_json = OUT_RES / "02_hyperprior_baseline.json"
    with open(out_json, "w") as f:
        json.dump({"benchmarks": benchmarks, "spatial_stats": spatial_stats}, f, indent=2)
    print(f"Saved metrics -> {out_json}")


if __name__ == "__main__":
    main()
