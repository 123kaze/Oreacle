#!/usr/bin/env python3
"""阶段 3D：真实硬量化上的条件重建与 CADC 式编码端量化对照。"""
import argparse
from dataclasses import dataclass
from importlib import import_module
import json
import math
from pathlib import Path
from statistics import mean
import time

from compressai.zoo import bmshj2018_hyperprior
import lpips
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms.functional import to_tensor

poc = import_module("04_sv_diffusion_poc")
CALIBRATION_IMAGES = {"kodim02.png", "kodim07.png", "kodim12.png", "kodim20.png"}
# 这些全局步长档位用于离线插值，不根据测试图选择部署步长。
RATE_FACTORS = (0.40, 0.60, 0.80, 0.90, 1.0, 1.10, 1.25, 1.65, 2.50, 3.0, 3.3, 3.6)
METRICS = ("bpp", "psnr", "lpips", "latent_mse")


@dataclass
class ImageLatents:
    name: str
    x: torch.Tensor
    y: torch.Tensor
    z_up: torch.Tensor
    scales: torch.Tensor
    scales_cpu: torch.Tensor
    z_bytes: int


class ResidualReconstructor(nn.Module):
    """在反量化的主潜变量上学习残差；是否输入超潜变量由对照组决定。"""

    def __init__(self, y_channels, z_channels, hidden=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(y_channels + z_channels + 1, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, y_channels, 3, padding=1),
        )
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)

    def forward(self, y_q, z_up, step):
        step_map = torch.ones_like(y_q[:, :1]) * math.log(step)
        z_feat = z_up.sign() * z_up.abs().log1p()
        return y_q + self.model(torch.cat((y_q, z_feat, step_map), dim=1))


class QuantizationModulator(nn.Module):
    """CADC 的 UGAQ 机制对照：用编码端可见的 y 和上采样后的 z_hat 预测尺度。"""

    def __init__(self, y_channels, z_channels):
        super().__init__()
        # 当前 Ballé 模型的两个潜空间通道数不同，先投影到主潜空间再取残差。
        self.z_projection = nn.Conv2d(z_channels, y_channels, 1, bias=False)
        self.model = nn.Sequential(
            nn.Conv2d(y_channels, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 1, 1),
        )
        nn.init.zeros_(self.model[-1].weight)
        nn.init.constant_(self.model[-1].bias, -2.0)

    def forward(self, y, z_up):
        # 解码器只收到归一化后量化的符号，不接收 m，也不做逆缩放。
        m = 1.0 + 2.0 * torch.sigmoid(self.model(y - self.z_projection(z_up)))
        return y / m


def image_roundtrip(codec, entropy, x, device, name):
    y = codec.g_a(poc.pad_to_multiple(x, 64))
    z = codec.h_a(y.abs()).cpu()
    z_stream = entropy.entropy_bottleneck.compress(z)
    z_hat = entropy.entropy_bottleneck.decompress(z_stream, z.shape[-2:])
    scales_cpu = entropy.h_s(z_hat).clamp_min(0.11)
    z_up = F.interpolate(z_hat.to(device), size=y.shape[-2:], mode="bilinear", align_corners=False)
    return ImageLatents(name, x, y, z_up, scales_cpu.to(device), scales_cpu, len(z_stream[0]))


@torch.no_grad()
def load_data(codec, entropy, device):
    paths = sorted(poc.KODAK_DIR.glob("*.png"))
    names = {p.name for p in paths}
    if len(paths) != 24 or not CALIBRATION_IMAGES | poc.TEST_IMAGES <= names:
        raise ValueError("需要完整的 24 张 Kodak 图像。")
    assert CALIBRATION_IMAGES.isdisjoint(poc.TEST_IMAGES)
    data = {"train": [], "calibration": [], "test": []}
    for path in paths:
        with Image.open(path) as image:
            x = to_tensor(image.convert("RGB")).unsqueeze(0).to(device)
        part = "test" if path.name in poc.TEST_IMAGES else "calibration" if path.name in CALIBRATION_IMAGES else "train"
        data[part].append(image_roundtrip(codec, entropy, x, device, path.name))
    return data


def sample_batch(train, rng, crop=10, size=4):
    ys, zs, scales, xs = [], [], [], []
    for index in rng.integers(0, len(train), size=size):
        item = train[index]
        # 只裁剪原图有效区域，避免把填充像素用于训练损失。
        h, w = (s // 16 for s in item.x.shape[-2:])
        top, left = rng.integers(0, h - crop + 1), rng.integers(0, w - crop + 1)
        for dst, field in zip((ys, zs, scales), (item.y, item.z_up, item.scales)):
            dst.append(field[:, :, top:top+crop, left:left+crop])
        xs.append(item.x[:, :, top*16:(top+crop)*16, left*16:(left+crop)*16])
    return tuple(torch.cat(fields) for fields in (ys, zs, scales, xs))


def train_models(codec, models, modulator, data, delta, steps, seed):
    rng = np.random.default_rng(seed)
    opts = {key: torch.optim.AdamW(net.parameters(), lr=3e-4) for key, net in models.items() if key != "cadc_ugaq"}
    opts["cadc_ugaq"] = torch.optim.AdamW([*models["cadc_ugaq"].parameters(), *modulator.parameters()], lr=3e-4)
    started = time.perf_counter()
    for train_step in range(1, steps + 1):
        y, z_up, sigma, x = sample_batch(data, rng)
        step = delta * math.exp(rng.uniform(math.log(0.55), math.log(1.85)))
        y_q = torch.round(y / step) * step
        losses = {}
        for key, net in models.items():
            opt = opts[key]
            opt.zero_grad()
            if key == "cadc_ugaq":
                symbols = modulator(y, z_up) / step
                # 前向真实舍入，反向用直通梯度；熵模型只依赖解码端可得的尺度。
                q = symbols + (symbols.round() - symbols).detach()
                estimate = net(q * step, torch.zeros_like(z_up), step)
                eff = (sigma / step).clamp_min(0.11) * math.sqrt(2.0)
                a = q.abs()
                p = 0.5 * (torch.erf((0.5 - a) / eff) - torch.erf((-0.5 - a) / eff))
                rate = -p.clamp_min(1e-9).log2().sum() / (x.shape[0] * x.shape[-2] * x.shape[-1])
            else:
                condition = torch.zeros_like(z_up) if key == "y_image" else z_up
                estimate = net(y_q, condition, step)
            if key == "yz_latent":
                loss = F.mse_loss(estimate, y)
            else:
                # 冻结解码器不等于禁止梯度经过它；只在解码后的中心区域计算像素 MSE。
                recon = codec.g_s(estimate)
                loss = F.mse_loss(recon[:, :, 32:-32, 32:-32], x[:, :, 32:-32, 32:-32])
                if key == "cadc_ugaq":
                    loss = loss + 0.005 * rate
            loss.backward()
            opt.step()
            if train_step == 1 or train_step % 50 == 0 or train_step == steps:
                losses[key] = loss.item()
        if losses:
            info = " | ".join(f"{key}={value:.5f}" for key, value in losses.items())
            print(f"[训练 {train_step}/{steps}，{time.perf_counter() - started:.1f}s] {info}")


@torch.no_grad()
def coded_symbols(gaussian, item, source_cpu, step, decode):
    # 真实编码 q；两端仅用 z_hat 和预先确定的全局步长构造同一张概率表。
    q = (source_cpu / step).round()
    indexes = gaussian.build_indexes(item.scales_cpu / step)
    streams = gaussian.compress(q, indexes)
    y_bytes = len(streams[0])
    total_bpp = 8 * (y_bytes + item.z_bytes) / math.prod(item.x.shape[-2:])
    if not decode:
        return total_bpp
    decoded = gaussian.decompress(streams, indexes, dtype=q.dtype)
    if not torch.equal(decoded, q):
        raise RuntimeError(f"主潜变量熵编码往返不一致。{item.name}")
    return decoded.to(item.y.device) * step, total_bpp, y_bytes


def calibrate_step(gaussian, items, sources, target):
    """只用校准图像选择一个全局步长；离散码率不精确单调，保留最接近的尝试值。"""
    lo, hi = 0.25, 16.0
    choices = []
    for _ in range(13):
        step = math.sqrt(lo * hi)
        rate = mean(coded_symbols(gaussian, item, src, step, False) for item, src in zip(items, sources))
        choices.append((abs(rate - target), step, rate))
        if rate > target:
            lo = step
        else:
            hi = step
    _, step, bpp = min(choices)
    return step, bpp


@torch.no_grad()
def evaluate(codec, gaussian, lpips_fn, models, modulator, test, uniform_step, paper_step):
    rows = []
    for item in test:
        h, w = item.x.shape[-2:]
        uniform_src = item.y.cpu()
        paper_src = modulator(item.y, item.z_up).cpu()
        for factor in RATE_FACTORS:
            step = uniform_step * factor
            y_q, uniform_rate, uniform_bytes = coded_symbols(gaussian, item, uniform_src, step, True)
            paper_delta = paper_step * factor
            paper_q, paper_rate, paper_bytes = coded_symbols(gaussian, item, paper_src, paper_delta, True)
            outputs = {
                "direct": (y_q, uniform_rate, uniform_bytes, step),
                "y_image": (models["y_image"](y_q, torch.zeros_like(item.z_up), step), uniform_rate, uniform_bytes, step),
                "yz_latent": (models["yz_latent"](y_q, item.z_up, step), uniform_rate, uniform_bytes, step),
                "yz_image": (models["yz_image"](y_q, item.z_up, step), uniform_rate, uniform_bytes, step),
                "cadc_ugaq": (models["cadc_ugaq"](paper_q, torch.zeros_like(item.z_up), paper_delta), paper_rate, paper_bytes, paper_delta),
            }
            for name, (latent, bpp, y_bytes, step_used) in outputs.items():
                x_hat = codec.g_s(latent)[:, :, :h, :w].clamp(0, 1)
                mse = F.mse_loss(x_hat, item.x).item()
                rows.append({
                    "image": item.name, "model": name, "factor": factor, "delta": step_used,
                    "bpp": bpp, "y_bytes": y_bytes, "z_bytes": item.z_bytes,
                    "psnr": -10.0 * math.log10(max(mse, 1e-12)),
                    "lpips": lpips_fn(item.x * 2 - 1, x_hat * 2 - 1).item(),
                    "latent_mse": F.mse_loss(latent, item.y).item(),
                })
        print(f"[评估] {item.name}，已完成 {len(RATE_FACTORS)} 个步长档位与熵编码往返")
    return rows


def score_summary(rows, target):
    """记录固定步长结果及同码率插值；不外推没有覆盖目标码率的图。"""
    curves = {}
    for row in rows:
        curves.setdefault(row["model"], {}).setdefault(row["image"], []).append(row)
    fixed, matched = {}, {}
    for name, images in curves.items():
        central = [next(p for p in points if p["factor"] == 1.0) for points in images.values()]
        fixed[name] = {metric: mean(p[metric] for p in central) for metric in METRICS}
        matched[name] = {}
        for image, points in images.items():
            ordered = sorted(points, key=lambda p: p["bpp"])
            exact = next((p for p in ordered if p["bpp"] == target), None)
            if exact is not None:
                matched[name][image] = {m: exact[m] for m in ("psnr", "lpips")}
                continue
            for lo, hi in zip(ordered, ordered[1:]):
                if lo["bpp"] < target < hi["bpp"]:
                    a = (target - lo["bpp"]) / (hi["bpp"] - lo["bpp"])
                    matched[name][image] = {m: lo[m] + a * (hi[m] - lo[m]) for m in ("psnr", "lpips")}
                    break
    paired_images = sorted(set.intersection(*(set(images) for images in matched.values())))
    paired = {
        name: {m: mean(points[im][m] for im in paired_images) for m in ("psnr", "lpips")}
        for name, points in matched.items()
    } if paired_images else {}
    return fixed, paired, paired_images, matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300, help="每组训练步数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bpp", type=float, default=0.20, help="用校准集选择此目标码率的全局步长")
    parser.add_argument("--output", type=Path, help="另存结果，不覆盖旧文件")
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.bpp < math.inf:
        parser.error("训练步数和目标码率必须为正数。")
    run = f"06_conditional_seed{args.seed}_{args.steps}steps_{args.bpp:g}bpp"
    output = args.output or poc.OUT_RES / f"{run}.json"
    checkpoint = poc.PROJECT_ROOT / "outputs" / "checkpoints" / f"{run}.pt"
    if output.exists():
        parser.error(f"结果已存在，请另选 --output。{output}")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = poc.get_device()
    print(f"=== 阶段 3D，设备 {device}，目标 {args.bpp:g} bpp ===")
    entropy = bmshj2018_hyperprior(quality=2, pretrained=True).eval().requires_grad_(False)
    entropy.update(force=True)
    codec = bmshj2018_hyperprior(quality=2, pretrained=True).to(device).eval().requires_grad_(False)
    gaussian = entropy.gaussian_conditional
    data = load_data(codec, entropy, device)
    print("数据划分", {k: [item.name for item in v] for k, v in data.items()})
    calib = data["calibration"]
    u_step, u_bpp = calibrate_step(gaussian, calib, [item.y.cpu() for item in calib], args.bpp)
    print(f"均匀量化校准，Δ={u_step:.5f}，实测 {u_bpp:.5f} bpp")
    # 各重建器同架构、同初始参数和同一批训练裁剪。
    first = ResidualReconstructor(entropy.M, entropy.N)
    models = nn.ModuleDict({key: ResidualReconstructor(entropy.M, entropy.N) for key in ("y_image", "yz_latent", "yz_image", "cadc_ugaq")})
    for model in models.values():
        model.load_state_dict(first.state_dict())
    models = models.to(device)
    modulator = QuantizationModulator(entropy.M, entropy.N).to(device)
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        models.load_state_dict(saved["reconstructors"])
        modulator.load_state_dict(saved["modulator"])
        print(f"复用权重 {checkpoint}")
    else:
        train_models(codec, models, modulator, data["train"], u_step, args.steps, args.seed)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint.open("xb") as f:
            torch.save({
                "reconstructors": {k: v.cpu() for k, v in models.state_dict().items()},
                "modulator": {k: v.cpu() for k, v in modulator.state_dict().items()},
            }, f)
    models.eval()
    modulator.eval()
    with torch.no_grad():
        paper_sources = [modulator(item.y, item.z_up).cpu() for item in calib]
    p_step, p_bpp = calibrate_step(gaussian, calib, paper_sources, args.bpp)
    print(f"CADC 式量化校准，Δ={p_step:.5f}，实测 {p_bpp:.5f} bpp")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    rows = evaluate(codec, gaussian, lpips_fn, models, modulator, data["test"], u_step, p_step)
    fixed, paired, paired_images, matched = score_summary(rows, args.bpp)
    for name, p in fixed.items():
        print(f"{name:10s} 实测 {p['bpp']:.5f} bpp | PSNR {p['psnr']:.4f} | LPIPS {p['lpips']:.6f}")
    for name, p in paired.items():
        print(f"{name:10s} 同码率插值，{len(paired_images)} 张 | PSNR {p['psnr']:.4f} | LPIPS {p['lpips']:.6f}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump({
            "target_bpp": args.bpp, "seed": args.seed, "steps": args.steps, "device": str(device),
            "splits": {k: [item.name for item in v] for k, v in data.items()},
            "calibration": {"uniform": {"delta": u_step, "bpp": u_bpp}, "cadc_ugaq": {"delta": p_step, "bpp": p_bpp}},
            "rate_definition": "实际 y 与 z 熵码流的有效载荷字节数，不含文件头。",
            "fixed_operating_point": fixed, "matched_at_target": paired,
            "matched_images": paired_images, "matched_per_image": matched, "per_image": rows,
        }, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"已保存 {output}")


if __name__ == "__main__":
    main()
