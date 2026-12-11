#!/usr/bin/env python3
"""阶段 3E：用不同随机种子与 Kodak 三折测试复核单步潜变量修正。"""
import argparse
from copy import deepcopy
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
from torch.nn import functional as F
from torchvision.transforms.functional import to_tensor

stage6 = import_module("06_conditional_reconstruction")
poc = stage6.poc
METHODS = ("direct", "y_image", "yz_image")
METRICS = ("psnr", "lpips")
RATE_FACTORS = tuple(sorted({0.30, 4.5, 6.0, *stage6.RATE_FACTORS}))


def split_folds(names):
    """仅按文件名划分。每张图恰好在一个折作为测试图。"""
    names = sorted(names)
    if len(names) != 24 or len(set(names)) != 24:
        raise ValueError("需要 24 张不同的 Kodak 图像。")
    for fold in range(3):
        test = names[fold::3]
        others = [name for name in names if name not in test]
        calibration = others[fold::4]
        train = [name for name in others if name not in calibration]
        yield {"train": train, "calibration": calibration, "test": test}


@torch.no_grad()
def load_images(codec, entropy, device):
    items = {}
    for path in sorted(poc.KODAK_DIR.glob("*.png")):
        with Image.open(path) as image:
            x = to_tensor(image.convert("RGB")).unsqueeze(0).to(device)
        items[path.name] = stage6.image_roundtrip(codec, entropy, x, device, path.name)
    return items


def fit_pair(codec, m, n, train, delta, steps, seed, device, checkpoint):
    torch.manual_seed(seed)
    first = stage6.ResidualReconstructor(m, n)
    models = {method: deepcopy(first).to(device) for method in METHODS[1:]}
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for method, net in models.items():
            net.load_state_dict(saved[method])
        print(f"复用权重 {checkpoint}")
    else:
        opts = {method: torch.optim.AdamW(net.parameters(), lr=3e-4) for method, net in models.items()}
        rng = np.random.default_rng(seed)
        started = time.perf_counter()
        for i in range(1, steps + 1):
            y, z, _, x = stage6.sample_batch(train, rng)
            step = delta * math.exp(rng.uniform(math.log(0.55), math.log(1.85)))
            y_q = torch.round(y / step) * step
            losses = []
            for method, net in models.items():
                opts[method].zero_grad()
                condition = z if method == "yz_image" else torch.zeros_like(z)
                pred = codec.g_s(net(y_q, condition, step))
                # 与阶段 3D 一致，冻结解码器并在中心区域计算图像 MSE。
                loss = F.mse_loss(pred[:, :, 32:-32, 32:-32], x[:, :, 32:-32, 32:-32])
                loss.backward()
                opts[method].step()
                if i == 1 or i % 100 == 0 or i == steps:
                    losses.append(f"{method}={loss.item():.6f}")
            if losses:
                print(f"[训练 {i}/{steps}，{time.perf_counter()-started:.1f}s] " + " | ".join(losses))
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint.open("xb") as file:
            torch.save({key: {k: v.cpu() for k, v in net.state_dict().items()} for key, net in models.items()}, file)
    return {method: net.eval() for method, net in models.items()}


def select_bracket(rates, target):
    """只根据熵码率选取最近的上下界，完全不看质量分数。"""
    ordered = sorted(rates.items(), key=lambda point: point[1])
    low = next((factor for factor, rate in reversed(ordered) if rate <= target), None)
    high = next((factor for factor, rate in ordered if rate >= target), None)
    return (low, high) if low is not None and high is not None else None


@torch.no_grad()
def prepare_test(gaussian, items, delta, target):
    prepared = {}
    for item in items:
        source = item.y.cpu()
        rates = {factor: stage6.coded_symbols(gaussian, item, source, delta * factor, False) for factor in RATE_FACTORS}
        bracket = select_bracket(rates, target)
        chosen = set((1.0, *bracket)) if bracket else {1.0}
        coded = {}
        for factor in sorted(chosen):
            point = stage6.coded_symbols(gaussian, item, source, delta * factor, True)
            if point[1] != rates[factor]:
                raise RuntimeError(f"{item.name} 的码率计数与熵编码往返不一致。")
            coded[factor] = point
        prepared[item.name] = (item, delta, rates, coded, bracket)
    return prepared


@torch.no_grad()
def score_fold(codec, lpips_fn, models, prepared, target, fold, seed):
    rows = []
    for name, (item, delta, rates, coded, bracket) in prepared.items():
        h, w = item.x.shape[-2:]
        scores = {}
        for factor, (y_q, bpp, y_bytes) in coded.items():
            step = delta * factor
            latents = {
                "direct": y_q,
                "y_image": models["y_image"](y_q, torch.zeros_like(item.z_up), step),
                "yz_image": models["yz_image"](y_q, item.z_up, step),
            }
            metrics = {}
            for method, latent in latents.items():
                x_hat = codec.g_s(latent)[:, :, :h, :w].clamp(0, 1)
                mse = F.mse_loss(x_hat, item.x).item()
                metrics[method] = {
                    "psnr": -10.0 * math.log10(max(mse, 1e-12)),
                    "lpips": lpips_fn(item.x * 2 - 1, x_hat * 2 - 1).item(),
                }
            scores[factor] = {"bpp": bpp, "y_bytes": y_bytes, "metrics": metrics}
        matched = None
        if bracket:
            a, b = bracket
            p, q = scores[a], scores[b]
            t = 0.0 if a == b else (target - p["bpp"]) / (q["bpp"] - p["bpp"])
            matched = {
                method: {m: (1 - t) * p["metrics"][method][m] + t * q["metrics"][method][m] for m in METRICS}
                for method in METHODS
            }
        rows.append({
            "image": name, "fold": fold, "seed": seed, "z_bytes": item.z_bytes,
            "delta": delta, "rate_grid": rates, "measured": scores,
            "bracket_factors": bracket, "matched_at_target": matched,
        })
    return rows


def stats_for(rows, paired):
    """先按图像平均种子；不把同一张图的两次评估当成独立样本。"""
    by_image = {}
    for row in rows:
        points = row["matched_at_target"] if paired else row["measured"][1.0]["metrics"]
        if points is not None:
            by_image.setdefault(row["image"], []).append(points)
    if not by_image:
        return {"images": 0, "metrics": {}, "contrasts": {}}
    per_image = {
        im: {method: {m: mean(p[method][m] for p in points) for m in METRICS} for method in METHODS}
        for im, points in by_image.items()
    }
    metrics = {method: {m: mean(p[method][m] for p in per_image.values()) for m in METRICS} for method in METHODS}
    contrasts = {}
    for a, b in (("y_image", "direct"), ("yz_image", "direct"), ("yz_image", "y_image")):
        pair = {}
        for m in METRICS:
            deltas = [p[a][m] - p[b][m] for p in per_image.values()]
            wins = sum(d > 0 for d in deltas) if m == "psnr" else sum(d < 0 for d in deltas)
            pair[m] = {"mean_delta": mean(deltas), "wins": wins}
        contrasts[f"{a}_vs_{b}"] = pair
    return {"images": len(by_image), "metrics": metrics, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[43, 123])
    parser.add_argument("--bpp", type=float, default=0.20)
    parser.add_argument("--output", type=Path, help="另存结果，不覆盖已有文件")
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.bpp < math.inf or len(args.seeds) != len(set(args.seeds)):
        parser.error("训练步数与码率必须为正，随机种子不能重复。")
    run = f"07_reconstruction_cv_{args.steps}steps_{args.bpp:g}bpp"
    seed_label = "_".join(map(str, args.seeds))
    output = args.output or poc.OUT_RES / f"{run}_seeds{seed_label}.json"
    if output.exists():
        parser.error(f"结果已存在，请用 --output 另存。{output}")
    torch.set_num_threads(4)
    device = poc.get_device()
    print(f"=== 阶段 3E，{device}，三折测试，种子 {args.seeds} ===")
    mk_codec = lambda: bmshj2018_hyperprior(quality=2, pretrained=True).eval().requires_grad_(False)
    entropy = mk_codec()
    entropy.update(force=True)
    codec = mk_codec().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    items = load_images(codec, entropy, device)
    gaussian = entropy.gaussian_conditional
    rows, folds = [], []
    for fold, split in enumerate(split_folds(items), start=1):
        train, calib, test = ([items[n] for n in split[part]] for part in ("train", "calibration", "test"))
        delta, bpp = stage6.calibrate_step(gaussian, calib, [item.y.cpu() for item in calib], args.bpp)
        folds.append({"fold": fold, "split": split, "delta": delta, "calibration_bpp": bpp})
        prepared = prepare_test(gaussian, test, delta, args.bpp)
        coverage = sum(value[-1] is not None for value in prepared.values())
        print(f"[折 {fold}] 训练/校准/测试 {len(train)}/{len(calib)}/{len(test)}，"
              f"校准 {bpp:.6f} bpp，目标覆盖 {coverage}/{len(test)}")
        for seed in args.seeds:
            print(f"[折 {fold}，种子 {seed}]")
            checkpoint = poc.PROJECT_ROOT / "outputs" / "checkpoints" / run / f"fold{fold}_seed{seed}.pt"
            models = fit_pair(codec, entropy.M, entropy.N, train, delta, args.steps, seed, device, checkpoint)
            rows.extend(score_fold(codec, lpips_fn, models, prepared, args.bpp, fold, seed))
    paired = stats_for(rows, True)
    fixed = stats_for(rows, False)
    seed_stats = {seed: stats_for([row for row in rows if row["seed"] == seed], True) for seed in args.seeds}
    fixed["bpp"] = mean(row["measured"][1.0]["bpp"] for row in rows)
    print(f"同码率配对图像 {paired['images']}/24")
    for method, result in paired["metrics"].items():
        print(f"  {method:10s}  PSNR {result['psnr']:.5f}  LPIPS {result['lpips']:.6f}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump({
            "device": str(device), "seeds": args.seeds, "steps": args.steps, "target_bpp": args.bpp,
            "folds": folds, "matched_at_target": paired, "fixed_operating_point": fixed,
            "matched_by_seed": seed_stats, "per_image": rows,
        }, file, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"已保存 {output}")


if __name__ == "__main__":
    main()
