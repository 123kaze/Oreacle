#!/usr/bin/env python3
"""第 29 阶段：分支决策双诊断（纯推理，无需训练，约 3 分钟）。

Part 1（α 放大与反向扫描，20 张 DIV2K 验证图 0831-0850）：
  直接加载已训练的 v2-smooth8 hz 权重，在 α ∈ {-8,-4,-2,-1,0,1,2,4,8,16} 上重新匹配真实字节，
  同时输出 +α vs -α 对称方向检验，区分“方向对但幅度小”与“解码端信息不足”。

Part 2（全额计费的 1-bit/2-bit 8×8 Oracle 可行性检验，8 张 DIV2K 校准图 0823-0830）：
  将 Stage 26 的 8×8 网格量化为 1-bit（64 bit = 8 B，含头 11 B）或 2-bit（128 bit = 16 B，含头 19 B），
  并将这 11 B / 19 B 实打实计入 actual_bytes 与 native 等字节匹配，检验超紧凑编码端分配的真实净收益。
"""

import argparse
import importlib.util
import json
from pathlib import Path
import statistics

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load_sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f'缺少依赖脚本: {filename}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v2 = load_sibling('heads27', '27_onedc_free_heads_v2.py')
free, base, rate = v2.free, v2.base, v2.free.rate


class ScaledHead(nn.Module):
    def __init__(self, head, alpha):
        super().__init__()
        self.head = head
        self.alpha = float(alpha)
        self.last_stats = {}

    def forward(self, h, z, mode):
        if self.alpha == 0.0:
            out = torch.zeros_like(h, dtype=torch.float32)
        else:
            out = (self.head(h, z, mode) * self.alpha).clamp(-1.0, 1.0)
            out = out - out.mean(dim=(-2, -1), keepdim=True)
        with torch.no_grad():
            bf16_d = torch.exp2(out).to(torch.bfloat16)
            self.last_stats = {
                'std_log2_step': float(out.std()),
                'max_abs_log2_step': float(out.abs().max()),
                'bf16_unique_deltas': int(torch.unique(bf16_d.float()).numel()),
                'bf16_active_frac': float((bf16_d != 1.0).float().mean()),
            }
        return out


def quantize_grid_1bit(grid_t):
    g = grid_t.float()
    g = g - g.mean(dim=(-2, -1), keepdim=True)
    amp = float(g.abs().mean())
    amp_q8 = max(0, min(255, int(round(amp * 256))))
    amp_hat = amp_q8 / 256.0
    signs = torch.where(g >= 0, torch.ones_like(g), -torch.ones_like(g))
    q_grid = signs * amp_hat
    q_grid = q_grid - q_grid.mean(dim=(-2, -1), keepdim=True)
    return q_grid, amp_q8


def quantize_grid_2bit(grid_t):
    """高斯最优 4 级 Lloyd-Max 标量量化（每格 2 bit，64 格 = 16 字节）。"""
    g = grid_t.float()
    g = g - g.mean(dim=(-2, -1), keepdim=True)
    std = float(g.std())
    std_q8 = max(0, min(255, int(round(std * 256))))
    std_hat = std_q8 / 256.0
    if std_hat <= 0:
        return torch.zeros_like(g), 0
    norm = g / std_hat
    # 4-level Lloyd-Max thresholds: -0.9816, 0, +0.9816; centroids: -1.5104, -0.4528, +0.4528, +1.5104
    q = torch.full_like(norm, 1.5104)
    q = torch.where(norm < 0.9816, torch.full_like(norm, 0.4528), q)
    q = torch.where(norm < 0.0, torch.full_like(norm, -0.4528), q)
    q = torch.where(norm < -0.9816, torch.full_like(norm, -1.5104), q)
    q_grid = q * std_hat
    q_grid = q_grid - q_grid.mean(dim=(-2, -1), keepdim=True)
    return q_grid, std_q8


def upsample_grid(grid_t, size=(32, 32)):
    up = F.interpolate(grid_t.float(), size=size, mode='bilinear', align_corners=False)
    return free.centered(up)


@torch.no_grad()
def match_with_custom_overhead(exp, mode, control, extra_bytes):
    """按指定真实头部/侧信息字节数 extra_bytes 重新与 native.bin 严格匹配总字节数。"""
    def encode_bytes(scale):
        data, _trace = exp.encode(mode, control, scale)
        body = data[free.HEADER.size:]
        return (bytes(extra_bytes) + body,)

    scale, _packed, trials = rate.match_bytes(encode_bytes, exp.target)
    data, trace = exp.encode(mode, control, scale)
    body = data[free.HEADER.size:]
    rgb, decoded = exp.decode(data, control)
    rate.verify_trace(trace, decoded)
    row = exp.score(rgb, body, extra_bytes)
    row.update(
        scale_q8=scale,
        extra_bytes=extra_bytes,
        trials=trials,
        roundtrip_exact=True,
        min_delta=float(trace['delta'].min()),
        max_delta=float(trace['delta'].max()),
        bf16_unique_deltas=int(torch.unique(trace['delta'].to(torch.bfloat16).float()).numel()),
    )
    return row


def paired_stats(rows, left, right, tolerance):
    matches = [r for r in rows if abs(r[left]['actual_bytes'] - r[right]['actual_bytes']) <= tolerance]
    result = {'n': len(matches), 'excluded': [r['image'] for r in rows if r not in matches]}
    if not matches:
        return result
    rng = np.random.default_rng(291)
    indexes = rng.integers(len(matches), size=(10000, len(matches)))
    for key in ('lpips', 'dists', 'ms_ssim', 'psnr_db', 'actual_bytes'):
        x, y = [np.array([r[k][key] for r in matches], dtype=np.float64) for k in (left, right)]
        diff = x - y
        result[key] = {'delta': float(diff.mean()), 'ci95': np.quantile(diff[indexes].mean(1), [.025, .975]).tolist()}
        if key != 'actual_bytes':
            result[key]['wins'] = int(((diff < 0) if key in ('lpips', 'dists') else (diff > 0)).sum())
        if key == 'lpips':
            result['relative_lpips_gain'] = float(1 - x.mean() / y.mean())
        if key == 'dists':
            result['relative_dists_gain'] = float(1 - x.mean() / y.mean())
    return result


def run_alpha_sweep(args, prepared):
    from safetensors.torch import load_file

    splits, model, device, metrics, lut, _ = prepared
    semantic_channels = model.codec_model.hyper_dec.feat_in[0].out_channels
    head = v2.FreeHeadV2(semantic_channels, grid=args.head_grid).to(device)
    head.load_state_dict(load_file(args.head_weights), strict=True)
    head.eval()

    alphas = [float(a) for a in args.alphas.split(',')]
    alpha_labels = [f'a_{a:g}' for a in alphas]
    out_dir = args.output / 'alpha_sweep'
    out_dir.mkdir(parents=True, exist_ok=False)

    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    rows = []
    for record in splits['calibration']:
        if record['name'] not in free.HEAD_IMAGES:
            continue
        exp = free.ImageExperiment(sub_args, model, device, metrics, lut, record)
        row = {'image': exp.name, 'native': exp.native_row}
        for a, label in zip(alphas, alpha_labels):
            scaled = ScaledHead(head, a).to(device).eval()
            res = match_with_custom_overhead(exp, 'hz', scaled, free.HEADER.size)
            res.update(scaled.last_stats)
            row[label] = res
        rows.append(row)
        print(f"[alpha] {exp.name}", {lbl: round(row[lbl]['lpips'], 5) for lbl in ('native', 'a_0', 'a_1', 'a_4', 'a_-4') if lbl in row}, flush=True)

    means = {
        lbl: {
            k: float(statistics.mean(r[lbl][k] for r in rows))
            for k in ('actual_bytes', 'bpp', 'lpips', 'dists', 'ms_ssim', 'psnr_db')
        }
        for lbl in ('native', *alpha_labels)
    }
    for lbl in alpha_labels:
        means[lbl]['std_log2_step'] = float(statistics.mean(r[lbl]['std_log2_step'] for r in rows))
        means[lbl]['bf16_unique_deltas'] = float(statistics.mean(r[lbl]['bf16_unique_deltas'] for r in rows))
        means[lbl]['bf16_active_frac'] = float(statistics.mean(r[lbl]['bf16_active_frac'] for r in rows))

    paired = {}
    for lbl in alpha_labels:
        paired[f'{lbl}__native'] = paired_stats(rows, lbl, 'native', args.byte_tolerance)
        if 'a_0' in alpha_labels and lbl != 'a_0':
            paired[f'{lbl}__a_0'] = paired_stats(rows, lbl, 'a_0', args.byte_tolerance)
    for pos in (1, 2, 4, 8):
        pl, nl = f'a_{pos}', f'a_{-pos}'
        if pl in alpha_labels and nl in alpha_labels:
            paired[f'{pl}__{nl}'] = paired_stats(rows, pl, nl, args.byte_tolerance)

    summary = {'alphas': alphas, 'means': means, 'paired': paired, 'images': [r['image'] for r in rows]}
    base.save_json(out_dir / 'summary.json', summary)
    return summary


def run_quantized_oracle(args, prepared):
    splits, model, device, metrics, lut, _ = prepared
    out_dir = args.output / 'quantized_oracle'
    out_dir.mkdir(parents=True, exist_ok=False)

    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    # extra_bytes:
    # - uncharged/uniform: 9 B (标准 OQ03 头)
    # - 1bit_charged_11B: 1 B mode + 1 B scale_q8 + 1 B amp_q8 + 8 B (64 bit) = 11 B
    # - 2bit_charged_19B: 1 B mode + 1 B scale_q8 + 1 B std_q8 + 16 B (128 bit) = 19 B
    arms = ('native', 'uniform_9B', 'oracle_fp32_9B', 'oracle_1bit_9B', 'oracle_2bit_9B',
            'oracle_1bit_charged_11B', 'oracle_2bit_charged_19B')
    rows = []
    for record in splits['calibration']:
        if record['name'] not in free.ORACLE_IMAGES:
            continue
        stem = Path(record['name']).stem
        src_dir = args.oracle_dir / stem
        src_res = json.loads((src_dir / 'result.json').read_text())
        best_r = src_res['best_restart']
        grid_np = np.load(src_dir / f'oracle_{best_r}_grid.npy', allow_pickle=False)
        grid_t = torch.from_numpy(grid_np).to(device).float()

        u_fp32 = upsample_grid(grid_t)
        q1_grid, amp1 = quantize_grid_1bit(grid_t)
        q2_grid, std2 = quantize_grid_2bit(grid_t)
        u_1bit = upsample_grid(q1_grid)
        u_2bit = upsample_grid(q2_grid)

        exp = free.ImageExperiment(sub_args, model, device, metrics, lut, record)
        row = {
            'image': exp.name,
            'amp1_q8': amp1,
            'std2_q8': std2,
            'native': exp.native_row,
            'uniform_9B': match_with_custom_overhead(exp, 'uniform', None, 9),
            'oracle_fp32_9B': match_with_custom_overhead(exp, 'oracle', u_fp32, 9),
            'oracle_1bit_9B': match_with_custom_overhead(exp, 'oracle', u_1bit, 9),
            'oracle_2bit_9B': match_with_custom_overhead(exp, 'oracle', u_2bit, 9),
            'oracle_1bit_charged_11B': match_with_custom_overhead(exp, 'oracle', u_1bit, 11),
            'oracle_2bit_charged_19B': match_with_custom_overhead(exp, 'oracle', u_2bit, 19),
        }
        rows.append(row)
        print(f"[qoracle] {exp.name}", {k: round(row[k]['lpips'], 5) for k in ('native', 'oracle_fp32_9B', 'oracle_1bit_charged_11B', 'oracle_2bit_charged_19B')}, flush=True)

    means = {
        arm: {
            k: float(statistics.mean(r[arm][k] for r in rows))
            for k in ('actual_bytes', 'bpp', 'y_bytes', 'z_bytes', 'header_bytes', 'lpips', 'dists', 'ms_ssim', 'psnr_db')
        }
        for arm in arms
    }
    paired = {}
    for arm in arms[1:]:
        paired[f'{arm}__native'] = paired_stats(rows, arm, 'native', args.byte_tolerance)
        if arm != 'uniform_9B':
            paired[f'{arm}__uniform_9B'] = paired_stats(rows, arm, 'uniform_9B', args.byte_tolerance)
    summary = {'means': means, 'paired': paired, 'images': [r['image'] for r in rows]}
    base.save_json(out_dir / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest', 'head-weights', 'oracle-dir', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=1.8)
    parser.add_argument('--head-grid', type=int, choices=(8, 32), default=8)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--alphas', type=str, default='-8,-4,-2,-1,0,1,2,4,8,16')
    args = parser.parse_args()

    if args.output.exists():
        parser.error('输出目录已存在')
    prepared = free.prepare(args)
    args.output.mkdir(parents=True, exist_ok=False)
    base.save_json(args.output / 'config.json', {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'manifest_sha256': base.sha256(args.manifest),
        'device': torch.cuda.get_device_name(),
    })

    s_alpha = run_alpha_sweep(args, prepared)
    s_qoracle = run_quantized_oracle(args, prepared)
    base.save_json(args.output / 'summary.json', {'alpha_sweep': s_alpha, 'quantized_oracle': s_qoracle})
    print('STAGE 29 DIAGNOSTIC DONE', flush=True)


if __name__ == '__main__':
    main()
