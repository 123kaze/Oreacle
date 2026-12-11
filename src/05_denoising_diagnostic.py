#!/usr/bin/env python3
"""第 3C 阶段。在同一量化输入上比较直接解码、单步去噪和八步去噪。"""
import argparse
from importlib import import_module
import json
import math
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from compressai.zoo import bmshj2018_hyperprior
from PIL import Image
from torchvision.transforms.functional import to_tensor

# 只复用阶段 3B 的定义，不运行它的入口、评估或绘图。
poc = import_module("04_sv_diffusion_poc")
SEED = 42
TRAIN_STEPS = 900
DENOISE_STEPS = 8
CHECKPOINT = poc.PROJECT_ROOT / "outputs" / "checkpoints" / f"05_denoiser_seed{SEED}_{TRAIN_STEPS}steps.pt"


@torch.no_grad()
def load_latents(codec, device, include_training):
    images = sorted(poc.KODAK_DIR.glob("*.png"))
    if len(images) != 24 or not poc.TEST_IMAGES.issubset({path.name for path in images}):
        raise ValueError("需要完整的 24 张 Kodak 图像与原有测试划分。")

    train_latents, test_items = [], []
    for path in images:
        is_test = path.name in poc.TEST_IMAGES
        if not is_test and not include_training:
            continue
        with Image.open(path) as image:
            x = to_tensor(image.convert("RGB")).unsqueeze(0).to(device)
        y = codec.g_a(poc.pad_to_multiple(x, 64))
        z_hat = torch.round(codec.h_a(y.abs()))
        scales = codec.h_s(z_hat).clamp(min=0.11)
        entropy_feat = poc.compute_discrete_entropy_map(scales) + 1.0
        if not is_test:
            train_latents.append(tuple(t.squeeze(0) for t in (y, scales, entropy_feat)))
            continue
        h, w = x.shape[-2:]
        _, z_lik = codec.entropy_bottleneck(z_hat, training=False)
        bpp_z = (-torch.log2(z_lik.clamp(min=1e-12)).sum() / (h * w)).item()
        test_items.append((path.name, x, y, scales, entropy_feat, bpp_z))
    return train_latents, test_items


def train_denoiser(denoiser, train_latents, device):
    """沿用阶段 3B 的训练设置，不把硬量化改进混进本次消融。"""
    opt = torch.optim.AdamW(denoiser.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAIN_STEPS, eta_min=2e-5)
    batch_size, crop = 16, 16
    started = time.perf_counter()
    denoiser.train()
    for step in range(1, TRAIN_STEPS + 1):
        ys, ss, hs = [], [], []
        for _ in range(batch_size):
            fields = train_latents[np.random.randint(len(train_latents))]
            lh, lw = fields[0].shape[-2:]
            top = np.random.randint(0, lh - crop + 1)
            left = np.random.randint(0, lw - crop + 1)
            patches = [t[:, top:top+crop, left:left+crop] for t in fields]
            if np.random.rand() < 0.5:
                patches = [t.flip(-1) for t in patches]
            if np.random.rand() < 0.5:
                patches = [t.flip(-2) for t in patches]
            for batch, patch in zip((ys, ss, hs), patches):
                batch.append(patch)
        y0, scales, entropy_feat = map(torch.stack, (ys, ss, hs))
        sigma = poc.sample_spatial_noise_map(entropy_feat, device)
        if step % 2 == 0:
            eps = torch.randn_like(y0)
        else:
            eps = torch.empty_like(y0).uniform_(-math.sqrt(3.0), math.sqrt(3.0))
        prediction = denoiser(y0 + sigma * eps, sigma, scales)
        weight = (sigma ** 2 + 1.5 ** 2) / ((sigma * 1.5) ** 2 + 1e-4)
        loss = (weight.clamp(max=10.0) * (prediction - y0) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0)
        opt.step()
        scheduler.step()
        if step == 1 or step % 150 == 0:
            print(f"  [训练 {step:3d}/{TRAIN_STEPS}] loss={loss.item():.4f}，耗时 {time.perf_counter() - started:.1f} 秒")


def quantize_at_rate(y, scales, entropy_feat, alpha, num_pixels, bpp_z, target_bpp):
    """使用阶段 3B 的码率估计和二分搜索，固定量化输入供所有去噪分支共用。"""
    spatial = (entropy_feat / entropy_feat.mean()).clamp(0.15, 6.0) ** alpha
    lo, hi = 0.25, 16.0
    for _ in range(16):
        mid = (lo + hi) * 0.5
        _, bpp_y = poc.exact_scaled_rate_bpp(y, scales, mid * spatial, num_pixels)
        if bpp_y + bpp_z > target_bpp:
            lo = mid
        else:
            hi = mid
    delta = ((lo + hi) * 0.5 * spatial).clamp(0.15, 20.0)
    y_q, bpp_y = poc.exact_scaled_rate_bpp(y, scales, delta, num_pixels)
    return y_q, delta, bpp_y + bpp_z


@torch.no_grad()
def evaluate(codec, denoiser, lpips_fn, test_items, target_bpp):
    per_image = []
    for schedule, alpha in (("uniform", 0.0), ("entropy_reverse_waterfill", -0.35)):
        for name, x, y, scales, entropy_feat, bpp_z in test_items:
            h, w = x.shape[-2:]
            y_q, delta, bpp = quantize_at_rate(y, scales, entropy_feat, alpha, h * w, bpp_z, target_bpp)
            sigma = delta / math.sqrt(12.0)
            one = poc.sv_ddim_denoise(denoiser, y_q, sigma, scales, steps=1)
            # 单步走完整个区间与八步轨迹的第一步不同，两者分别记录。
            first_of_eight = torch.lerp(y_q, one, 1 / DENOISE_STEPS)
            eight = poc.sv_ddim_denoise(denoiser, y_q, sigma, scales, steps=DENOISE_STEPS)
            for protocol, latent in (("0", y_q), ("1_of_8", first_of_eight), ("1", one), ("8", eight)):
                x_hat = codec.g_s(latent)[:, :, :h, :w].clamp(0, 1)
                mse = F.mse_loss(x_hat, x).item()
                per_image.append({
                    "image": name,
                    "schedule": schedule,
                    "protocol": protocol,
                    "bpp": bpp,
                    "latent_mse": F.mse_loss(latent, y).item(),
                    "image_mse": mse,
                    "psnr": -10.0 * math.log10(max(mse, 1e-12)),
                    "lpips": lpips_fn(x * 2 - 1, x_hat * 2 - 1).item(),
                })
    return per_image


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["schedule"], row["protocol"]), []).append(row)
    summary = {}
    for (schedule, protocol), group in groups.items():
        summary.setdefault(schedule, {})[protocol] = {
            metric: float(np.mean([row[metric] for row in group]))
            for metric in ("bpp", "latent_mse", "image_mse", "psnr", "lpips")
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpp", type=float, default=0.20, help="目标估计码率，默认 0.20 bpp")
    parser.add_argument("--output", type=Path, help="另存 JSON，不覆盖现有文件")
    args = parser.parse_args()
    if not 0 < args.bpp < math.inf:
        parser.error("--bpp 必须为有限正数")
    output = args.output or poc.OUT_RES / f"05_denoising_diagnostic_{args.bpp:g}bpp.json"
    if output.exists():
        parser.error(f"结果已存在，请用 --output 指定新文件。{output}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = poc.get_device()
    has_checkpoint = CHECKPOINT.is_file()
    print(f"=== 阶段 3C 去噪诊断（设备 {device}，目标 {args.bpp:g} bpp） ===")
    codec = bmshj2018_hyperprior(quality=2, pretrained=True).to(device).eval().requires_grad_(False)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    train_latents, test_items = load_latents(codec, device, include_training=not has_checkpoint)
    denoiser = poc.SpatiallyVaryingLatentDenoiser().to(device)
    if has_checkpoint:
        denoiser.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
        print(f"复用去噪器权重 {CHECKPOINT}")
    else:
        print(f"首次训练去噪器，使用 {len(train_latents)} 张训练图，不运行阶段 3B 评估。")
        train_denoiser(denoiser, train_latents, device)
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        with CHECKPOINT.open("xb") as f:
            torch.save({key: value.cpu() for key, value in denoiser.state_dict().items()}, f)
        print(f"已保存去噪器权重 {CHECKPOINT}")

    rows = evaluate(codec, denoiser.eval(), lpips_fn, test_items, args.bpp)
    summary = summarize(rows)
    for schedule, protocols in summary.items():
        for protocol, p in protocols.items():
            print(f"{schedule:26s} {protocol:6s} bpp={p['bpp']:.6f} | 潜变量 MSE={p['latent_mse']:.6f} | "
                  f"PSNR={p['psnr']:.3f} dB | LPIPS={p['lpips']:.5f}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump({
            "target_bpp": args.bpp,
            "seed": SEED,
            "train_steps": TRAIN_STEPS,
            "device": str(device),
            "checkpoint": str(CHECKPOINT.relative_to(poc.PROJECT_ROOT)),
            "test_images": [item[0] for item in test_items],
            "protocols": {"0": "直接解码", "1_of_8": "八步轨迹的第一步", "1": "单步从初始噪声尺度走到零", "8": "完整八步轨迹"},
            "summary": summary,
            "per_image": rows,
        }, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"已保存逐图结果 {output}")


if __name__ == "__main__":
    main()
