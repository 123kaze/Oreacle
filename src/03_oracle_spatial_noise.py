#!/usr/bin/env python3
"""
第 3 阶段（核心概念验证），在 Kodak 数据集上诊断 Oracle 与解析式空间噪声分配。

使用固定的预训练超先验编解码器
（bmshj2018_hyperprior，q=2）直接检验核心研究假设。
  给定潜变量 y = g_a(x) 和超先验尺度 sigma_e = h_s(z_hat)，
  引入随空间位置变化的量化步长（噪声尺度）Delta(h, w) > 0。
      y_hat = Delta * round(y / Delta)
  在 N(0, sigma_e^2) 下用 Delta 量化时，根据下式计算无额外开销的精确条件码率。
      P(k | sigma_e, Delta) = Phi((k+0.5)*Delta/sigma_e) - Phi((k-0.5)*Delta/sigma_e)

第 1 部分 · 解析调度策略（24 张 Kodak 图像的率失真与率感知曲线）
  比较均匀基线、由 sigma_rms 引导的策略和由局部熵 H_i 引导的策略，
  包括反向注水（alpha<0）以及高熵丢弃／纹理松弛（alpha>0）。

第 2 部分 · 逐图像 Oracle 上界（MSE-Oracle 与 LPIPS-Oracle，统一采用 STE）
  使用 Adam 直接优化 s(h, w) = log Delta(h, w)，结合直通估计器（STE）重建
  和精确的可微分码率代理，衡量可提升的空间，并计算 Spearman 秩相关系数 rho(Delta*, H_i)。
"""
import json
import math
from pathlib import Path

import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from torchvision.transforms.functional import to_tensor
from compressai.zoo import bmshj2018_hyperprior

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
        return x
    return F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")


def exact_scaled_rate_bpp(y: torch.Tensor, scales: torch.Tensor, delta: torch.Tensor, num_pixels: int, soft: bool = False):
    delta = delta.clamp(min=0.15, max=20.0)
    scales = scales.clamp(min=0.11)
    y_scaled = y / delta

    if soft:
        u = torch.empty_like(y_scaled).uniform_(-0.5, 0.5)
        center = y_scaled + u
        q_ste = y_scaled + (torch.round(y_scaled) - y_scaled).detach()
        y_hat = q_ste * delta
    else:
        q = torch.round(y_scaled)
        center = q
        y_hat = q * delta

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    eff_sigma = scales / delta
    upper = 0.5 * (1.0 + torch.erf((center + 0.5) * inv_sqrt2 / eff_sigma))
    lower = 0.5 * (1.0 + torch.erf((center - 0.5) * inv_sqrt2 / eff_sigma))
    probs = (upper - lower).clamp(min=1e-12)
    bpp_y = (-torch.log2(probs).sum()) / num_pixels
    return y_hat, bpp_y


def z_rate_bpp(model, z_hat: torch.Tensor, num_pixels: int) -> float:
    _, z_likelihoods = model.entropy_bottleneck(z_hat, training=False)
    return float((-torch.log2(z_likelihoods.clamp(min=1e-12)).sum() / num_pixels).item())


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


def image_lap_energy(x: torch.Tensor, out_hw):
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    lap_k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    lap = F.conv2d(gray, lap_k, padding=1) ** 2
    return F.adaptive_avg_pool2d(lap, out_hw).squeeze().cpu().numpy()


@torch.no_grad()
def evaluate_analytical_schedules(model, cached_items, lpips_fn):
    schedules = [
        ("Uniform (Baseline)", "sigma", 0.0),
        ("Sigma-RevWF (a=-0.35)", "sigma", -0.35),
        ("Sigma-Drop (a=+0.35)", "sigma", +0.35),
        ("H_i-RevWF (a=-0.35)", "H", -0.35),
        ("H_i-Drop (a=+0.25)", "H", +0.25),
        ("H_i-Drop (a=+0.50)", "H", +0.50),
        ("MI-Equalized (a=+1.0)", "sigma", +1.00),
    ]
    c_values = [0.7, 1.0, 1.5, 2.2, 3.2, 4.5]
    results = {}

    for sched_name, feat_key, alpha in schedules:
        curve = []
        for c in c_values:
            bpps, psnrs, lpipss = [], [], []
            for item in cached_items:
                y = item["y"]
                scales = item["scales"]
                feat = item["sigma_rms"] if feat_key == "sigma" else (item["H_map"] + 1.0)
                norm_f = (feat / feat.mean()).clamp(min=0.15, max=6.0)
                delta = (c * (norm_f ** alpha)).clamp(min=0.15, max=20.0)

                y_hat, bpp_y = exact_scaled_rate_bpp(y, scales, delta, item["num_pixels"], soft=False)
                x_hat = model.g_s(y_hat)[:, :, :item["h"], :item["w"]].clamp(0, 1)
                x_orig = item["x"]

                mse = F.mse_loss(x_orig, x_hat).item()
                psnr = -10.0 * math.log10(max(mse, 1e-12))
                lp = lpips_fn(x_orig * 2 - 1, x_hat * 2 - 1).item()
                bpps.append(bpp_y.item() + item["bpp_z"])
                psnrs.append(psnr)
                lpipss.append(lp)
            curve.append({
                "c": c,
                "bpp": float(np.mean(bpps)),
                "psnr": float(np.mean(psnrs)),
                "lpips": float(np.mean(lpipss)),
            })
        results[sched_name] = curve
        mid = curve[2]
        low = curve[4]
        print(
            f"[{sched_name:24s}] @c=1.5: bpp={mid['bpp']:.4f}, PSNR={mid['psnr']:.2f}, LPIPS={mid['lpips']:.4f} | "
            f"@c=3.2: bpp={low['bpp']:.4f}, PSNR={low['psnr']:.2f}, LPIPS={low['lpips']:.4f}"
        )
    return results


def optimize_oracle_for_image(model, item, lpips_fn, objective: str, lmbda: float, steps: int = 100, lr: float = 0.06):
    y = item["y"]
    scales = item["scales"]
    x_orig = item["x"]
    h, w = item["h"], item["w"]
    _, _, lh, lw = y.shape

    log_delta = torch.full((1, 1, lh, lw), math.log(2.0), device=y.device, requires_grad=True)
    opt = torch.optim.Adam([log_delta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for _ in range(steps):
        opt.zero_grad()
        delta = torch.exp(log_delta).clamp(min=0.2, max=15.0)
        y_hat, bpp_y = exact_scaled_rate_bpp(y, scales, delta, item["num_pixels"], soft=True)
        x_hat = model.g_s(y_hat)[:, :, :h, :w].clamp(0, 1)
        dist = F.mse_loss(x_orig, x_hat) if objective == "mse" else lpips_fn(x_orig * 2 - 1, x_hat * 2 - 1).mean()
        loss = bpp_y + lmbda * dist
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        delta_opt = torch.exp(log_delta).clamp(min=0.2, max=15.0)
        y_hat, bpp_y = exact_scaled_rate_bpp(y, scales, delta_opt, item["num_pixels"], soft=False)
        x_hat = model.g_s(y_hat)[:, :, :h, :w].clamp(0, 1)
        psnr = -10.0 * math.log10(max(F.mse_loss(x_orig, x_hat).item(), 1e-12))
        lp = lpips_fn(x_orig * 2 - 1, x_hat * 2 - 1).item()
        total_bpp = bpp_y.item() + item["bpp_z"]

        # 搜索与 Oracle 码率匹配的均匀量化基线
        lo, hi = 0.2, 18.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            _, b_mid = exact_scaled_rate_bpp(y, scales, torch.full_like(delta_opt, mid), item["num_pixels"], soft=False)
            if (b_mid.item() + item["bpp_z"]) > total_bpp:
                lo = mid
            else:
                hi = mid
        c_match = 0.5 * (lo + hi)
        y_hat_u, bpp_yu = exact_scaled_rate_bpp(y, scales, torch.full_like(delta_opt, c_match), item["num_pixels"], soft=False)
        x_hat_u = model.g_s(y_hat_u)[:, :, :h, :w].clamp(0, 1)
        psnr_u = -10.0 * math.log10(max(F.mse_loss(x_orig, x_hat_u).item(), 1e-12))
        lp_u = lpips_fn(x_orig * 2 - 1, x_hat_u * 2 - 1).item()

    vh, vw = h // 16, w // 16
    d_map = delta_opt[0, 0, :vh, :vw].cpu().numpy()
    s_map = item["sigma_rms"][0, 0, :vh, :vw].cpu().numpy()
    h_map = item["H_map"][0, 0, :vh, :vw].cpu().numpy()
    lap_map = item["lap_map"]

    return {
        "image": item["name"],
        "objective": objective,
        "bpp": total_bpp,
        "psnr": psnr,
        "lpips": lp,
        "uniform_matched_bpp": bpp_yu.item() + item["bpp_z"],
        "uniform_matched_psnr": psnr_u,
        "uniform_matched_lpips": lp_u,
        "delta_psnr_gain": psnr - psnr_u,
        "delta_lpips_gain": lp_u - lp,
        "rho_delta_sigma": float(spearmanr(d_map.ravel(), s_map.ravel()).statistic),
        "rho_delta_H": float(spearmanr(d_map.ravel(), h_map.ravel()).statistic),
        "rho_delta_lap": float(spearmanr(d_map.ravel(), lap_map.ravel()).statistic),
        "delta_map": d_map,
    }


def main():
    device = get_device()
    print(f"=== Stage 3 Oracle & Spatial Schedule Diagnostic (device={device}) ===")
    images = sorted(KODAK_DIR.glob("*.png"))
    model = bmshj2018_hyperprior(quality=2, pretrained=True).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    cached_items = []
    with torch.no_grad():
        for path in images:
            img = Image.open(path).convert("RGB")
            x = to_tensor(img).unsqueeze(0).to(device)
            _, _, h, w = x.shape
            x_pad = pad_to_multiple(x, 64)
            y = model.g_a(x_pad)
            z_hat = torch.round(model.h_a(torch.abs(y)))
            scales = model.h_s(z_hat).clamp(min=0.11)
            sigma_rms = torch.sqrt((scales ** 2).mean(dim=1, keepdim=True))
            H_map = compute_discrete_entropy_map(scales)
            bpp_z = z_rate_bpp(model, z_hat, h * w)
            lap_map = image_lap_energy(x, (h // 16, w // 16))
            cached_items.append({
                "name": path.name,
                "img_np": np.asarray(img),
                "x": x,
                "h": h,
                "w": w,
                "num_pixels": h * w,
                "y": y,
                "scales": scales,
                "sigma_rms": sigma_rms,
                "H_map": H_map,
                "bpp_z": bpp_z,
                "lap_map": lap_map,
            })

    print("\n--- Part 1: Analytical Schedules on Kodak (24 images) ---")
    analytical_results = evaluate_analytical_schedules(model, cached_items, lpips_fn)

    print("\n--- Part 2: Per-Image Oracle Optimization (6 diverse Kodak images, STE-aligned) ---")
    pick_names = {"kodim01.png", "kodim04.png", "kodim05.png", "kodim13.png", "kodim15.png", "kodim23.png"}
    subset = [it for it in cached_items if it["name"] in pick_names]
    mse_oracles, lpips_oracles, oracle_maps = [], [], {}

    for idx, item in enumerate(subset):
        res_mse = optimize_oracle_for_image(model, item, lpips_fn, "mse", lmbda=120.0, steps=100, lr=0.06)
        res_lp = optimize_oracle_for_image(model, item, lpips_fn, "lpips", lmbda=1.4, steps=100, lr=0.06)
        if item["name"] in ("kodim01.png", "kodim04.png", "kodim05.png", "kodim23.png"):
            oracle_maps[item["name"]] = {
                "img": item["img_np"],
                "H": item["H_map"][0, 0, :item["h"] // 16, :item["w"] // 16].cpu().numpy(),
                "delta_mse": res_mse["delta_map"],
                "delta_lpips": res_lp["delta_map"],
                "rho_mse": res_mse["rho_delta_H"],
                "rho_lp": res_lp["rho_delta_H"],
            }
        res_mse_clean = {k: v for k, v in res_mse.items() if k != "delta_map"}
        res_lp_clean = {k: v for k, v in res_lp.items() if k != "delta_map"}
        mse_oracles.append(res_mse_clean)
        lpips_oracles.append(res_lp_clean)
        print(
            f"  [{idx+1:02d}/{len(subset)}] {item['name']} | "
            f"MSE-Oracle: bpp={res_mse_clean['bpp']:.3f}, dPSNR={res_mse_clean['delta_psnr_gain']:+.2f}dB, "
            f"rho(Δ*,H)={res_mse_clean['rho_delta_H']:+.3f} | "
            f"LPIPS-Oracle: bpp={res_lp_clean['bpp']:.3f}, dLPIPS={res_lp_clean['delta_lpips_gain']:+.4f} "
            f"(PSNR {res_lp_clean['delta_psnr_gain']:+.2f}dB), rho(Δ*,H)={res_lp_clean['rho_delta_H']:+.3f}"
        )

    oracle_summary = {
        "mse_oracle": {
            "mean_bpp": float(np.mean([r["bpp"] for r in mse_oracles])),
            "mean_psnr_gain_db": float(np.mean([r["delta_psnr_gain"] for r in mse_oracles])),
            "mean_lpips_gain": float(np.mean([r["delta_lpips_gain"] for r in mse_oracles])),
            "mean_rho_delta_sigma": float(np.mean([r["rho_delta_sigma"] for r in mse_oracles])),
            "mean_rho_delta_H": float(np.mean([r["rho_delta_H"] for r in mse_oracles])),
            "mean_rho_delta_lap": float(np.mean([r["rho_delta_lap"] for r in mse_oracles])),
        },
        "lpips_oracle": {
            "mean_bpp": float(np.mean([r["bpp"] for r in lpips_oracles])),
            "mean_psnr_gain_db": float(np.mean([r["delta_psnr_gain"] for r in lpips_oracles])),
            "mean_lpips_gain": float(np.mean([r["delta_lpips_gain"] for r in lpips_oracles])),
            "mean_rho_delta_sigma": float(np.mean([r["rho_delta_sigma"] for r in lpips_oracles])),
            "mean_rho_delta_H": float(np.mean([r["rho_delta_H"] for r in lpips_oracles])),
            "mean_rho_delta_lap": float(np.mean([r["rho_delta_lap"] for r in lpips_oracles])),
        },
    }

    print("\n================ ORACLE DIAGNOSTIC SUMMARY ================")
    for k, v in oracle_summary.items():
        print(f"{k}:")
        for mk, mv in v.items():
            print(f"  {mk:26s}: {mv:+.4f}")

    # 图 1 展示各解析调度策略的率失真与率感知曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = {
        "Uniform (Baseline)": "#1f77b4",
        "Sigma-RevWF (a=-0.35)": "#7f7f7f",
        "Sigma-Drop (a=+0.35)": "#ff7f0e",
        "H_i-RevWF (a=-0.35)": "#2ca02c",
        "H_i-Drop (a=+0.25)": "#e377c2",
        "H_i-Drop (a=+0.50)": "#d62728",
        "MI-Equalized (a=+1.0)": "#9467bd",
    }
    for name, curve in analytical_results.items():
        bpps = [p["bpp"] for p in curve]
        psnrs = [p["psnr"] for p in curve]
        lps = [p["lpips"] for p in curve]
        lw = 2.6 if "Baseline" in name else 1.8
        ls = "-" if ("Baseline" in name or "H_i" in name) else "--"
        ax1.plot(bpps, psnrs, marker="o", lw=lw, ls=ls, label=name, color=colors[name])
        ax2.plot(bpps, lps, marker="o", lw=lw, ls=ls, label=name, color=colors[name])

    ax1.set_xlabel("Bitrate (bpp)", fontsize=11)
    ax1.set_ylabel("PSNR (dB) ↑", fontsize=11)
    ax1.set_title("Kodak 24-img: Rate-Distortion (PSNR) by Spatial Schedule", fontsize=11.5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.set_xlabel("Bitrate (bpp)", fontsize=11)
    ax2.set_ylabel("LPIPS (Alex) ↓", fontsize=11)
    ax2.set_title("Kodak 24-img: Rate-Perception (LPIPS) by Spatial Schedule", fontsize=11.5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    rd_path = OUT_FIG / "02_spatial_schedule_rdp.png"
    plt.savefig(rd_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved RDP curve -> {rd_path}")

    # 图 2 对比局部熵 H_i 与 Oracle-MSE、Oracle-LPIPS 各自的最优量化步长 Delta*
    show_names = [n for n in ("kodim01.png", "kodim04.png", "kodim05.png", "kodim23.png") if n in oracle_maps]
    fig, axes = plt.subplots(len(show_names), 4, figsize=(15, 3.3 * len(show_names)))
    if len(show_names) == 1:
        axes = axes[None, :]
    for row, name in enumerate(show_names):
        d = oracle_maps[name]
        axes[row, 0].imshow(d["img"])
        axes[row, 0].set_ylabel(name, fontsize=11, fontweight="bold")
        im1 = axes[row, 1].imshow(d["H"], cmap="magma", interpolation="bilinear")
        plt.colorbar(im1, ax=axes[row, 1], fraction=0.046, pad=0.02)
        im2 = axes[row, 2].imshow(np.log2(d["delta_mse"]), cmap="coolwarm", interpolation="bilinear")
        plt.colorbar(im2, ax=axes[row, 2], fraction=0.046, pad=0.02)
        axes[row, 2].set_xlabel(f"rho(Δ*, H_i) = {d['rho_mse']:+.2f}", fontsize=9.5)
        im3 = axes[row, 3].imshow(np.log2(d["delta_lpips"]), cmap="coolwarm", interpolation="bilinear")
        plt.colorbar(im3, ax=axes[row, 3], fraction=0.046, pad=0.02)
        axes[row, 3].set_xlabel(f"rho(Δ*, H_i) = {d['rho_lp']:+.2f}", fontsize=9.5)

        for col in range(4):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        if row == 0:
            axes[row, 0].set_title("Original Image", fontsize=11)
            axes[row, 1].set_title(r"Local Entropy $H_i$ (bits/cell)", fontsize=11)
            axes[row, 2].set_title(r"Oracle-MSE $\log_2 \Delta^*$ (Red=More Noise)", fontsize=10.5)
            axes[row, 3].set_title(r"Oracle-LPIPS $\log_2 \Delta^*$ (Red=More Noise)", fontsize=10.5)

    plt.suptitle("Core Diagnostic: Do MSE-Oracle & LPIPS-Oracle Agree with Local Entropy H_i?", fontsize=13, y=0.995)
    plt.tight_layout()
    ora_path = OUT_FIG / "03_oracle_mse_vs_lpips_maps.png"
    plt.savefig(ora_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Oracle maps -> {ora_path}")

    with open(OUT_RES / "03_oracle_diagnostic.json", "w") as f:
        json.dump({
            "analytical_schedules": analytical_results,
            "oracle_summary": oracle_summary,
            "mse_oracles": mse_oracles,
            "lpips_oracles": lpips_oracles,
        }, f, indent=2)
    print(f"Saved JSON -> {OUT_RES / '03_oracle_diagnostic.json'}")


if __name__ == "__main__":
    main()
