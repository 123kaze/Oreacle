#!/usr/bin/env python3
"""第 28 阶段：OneDC 空间量化收益的机制分离诊断。

直接复用第 24 / 第 26 阶段已优化出的 Oracle 量化图，在相同 8 张 DIV2K 校准图上分离六种因素：
1. native             : 原版 OneDC 基准
2. uniform            : 标准字节匹配统一步长
3. global_oracle      : 公平搜索预算的全局步长 Oracle（在 ±byte_tolerance 内选最优感知全局 scale_q8）
4. spatial_oracle     : 已优化空间量化图（含真实比特流重编码与符号重分配）
5. shuffled_oracle    : 空间打乱的最优量化图（验证空间对应关系；同时报告 3 次平均与 3 次最优）
6. random_smooth      : 与最优图同幅度的 8×8 随机平滑图（排除随机扰动与候选筛选红利；报告 3 次平均与最优）
7. dequant_only       : 完全不改 native 码流与四分块上下文，仅在解码完成后对整数残差 q 施加空间反量化 Δ_i

同时输出：
- 整数符号翻转率（全部位置 / 原非零位置 / 原零位置）
- Oracle 步长图与条件熵图 H 的 Pearson / Spearman 相关系数
- bfloat16 下实际生效的离散步长档位数与活跃像素比例
"""

import argparse
import importlib.util
import json
import math
from pathlib import Path
import statistics
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F


spec = importlib.util.spec_from_file_location('free23', Path(__file__).with_name('23_onedc_free_allocation.py'))
if spec is None or spec.loader is None:
    raise ImportError('缺少第 23 阶段脚本 23_onedc_free_allocation.py')
free = importlib.util.module_from_spec(spec)
spec.loader.exec_module(free)
base, rate, spatial = free.base, free.rate, free.spatial


def rankdata(x):
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_x = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson_spearman(a, b):
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0, 0.0
    p = float(np.corrcoef(x, y)[0, 1])
    s = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    return p, s


def shuffle_map(u, grid_arr, seed):
    rng = torch.Generator().manual_seed(seed)
    if grid_arr is not None:
        g = grid_arr.clone()
        cells = g.shape[-2] * g.shape[-1]
        perm = torch.randperm(cells, generator=rng).to(g.device)
        shuffled_g = g.flatten(2).index_select(2, perm).reshape_as(g)
        up = F.interpolate(shuffled_g, size=u.shape[-2:], mode='bilinear', align_corners=False)
        return free.centered(up)
    cells = u.shape[-2] * u.shape[-1]
    perm = torch.randperm(cells, generator=rng).to(u.device)
    return free.centered(u.flatten(2).index_select(2, perm).reshape_as(u))


def random_smooth_map(target_std, shape, device, seed, grid=8):
    if target_std <= 0:
        return torch.zeros(shape, device=device, dtype=torch.float32)
    rng = torch.Generator().manual_seed(seed)
    coarse = torch.randn((1, 1, grid, grid), generator=rng, dtype=torch.float32).to(device)
    up = F.interpolate(coarse, size=shape[-2:], mode='bilinear', align_corners=False)
    up = free.centered(up)
    cur_std = float(up.std())
    if cur_std > 0:
        up = up * (target_std / cur_std)
    return up


@torch.no_grad()
def run_dequant_only(exp, delta_map):
    """解码完全原版 native.bin，保持四分块自回归上下文不变，仅在最终 y_hat 上做空间反量化修正。"""
    codec = exp.codec
    diag = {}

    def patched_decompress(params, a1, a2, a3, prior, y_spatial_prior_reduction=None):
        scales, means, context, masks = spatial.setup(codec, params, y_spatial_prior_reduction, params.dtype)
        recovered = None
        mu_parts, q_parts = [], []
        for i, mask in enumerate(masks):
            if i:
                scales, means = spatial.contextual_prediction(prior, (a1, a2, a3)[i - 1], recovered, context)
            mean_part = means * mask
            scale_part = scales * mask
            scales_packed = codec.combine_for_writing(scale_part)
            values = codec.gaussian_encoder.decode_stream(scales_packed, means.dtype, means.device)
            quantized = torch.cat((values,) * 4, dim=1) * mask
            current = quantized + mean_part
            recovered = current if recovered is None else recovered + current
            mu_parts.append(mean_part)
            q_parts.append(quantized)
        mu_total = (mu_parts[0] + mu_parts[1]) + (mu_parts[2] + mu_parts[3])
        q_total = (q_parts[0] + q_parts[1]) + (q_parts[2] + q_parts[3])
        if not torch.equal(recovered, q_total + mu_total):
            raise RuntimeError('Dequant-only 原版潜变量分解校验失败')
        d = delta_map.to(device=recovered.device, dtype=recovered.dtype)
        y_hat_mod = (q_total * d + mu_total).to(recovered.dtype)
        diag['y_hat_l2_diff'] = float((y_hat_mod.float() - recovered.float()).pow(2).mean().sqrt())
        diag['unique_deltas'] = int(torch.unique(d.float()).numel())
        return y_hat_mod

    with patch.object(codec, 'decompress_four_part_prior', side_effect=patched_decompress):
        rgb = exp.model.decode(stream=exp.native)
    report = exp.score(rgb, exp.native, 0)
    report.update(diag)
    return report, rgb


@torch.no_grad()
def run_global_oracle(exp, max_scale=24):
    """在 ±byte_tolerance 字节容差内穷举全局均匀步长 scale_q8，选感知损失最低的候选。"""
    args = exp.args
    candidates = []
    for scale in range(-max_scale, max_scale + 1):
        data, trace = exp.encode('uniform', None, scale)
        byte_err = len(data) - exp.target
        if abs(byte_err) <= args.byte_tolerance:
            rgb, decoded = exp.decode(data, None)
            rate.verify_trace(trace, decoded)
            row = exp.score(rgb, data[free.HEADER.size:], free.HEADER.size)
            row['scale_q8'] = scale
            row['perception'] = args.lpips_weight * row['lpips'] + args.dists_weight * row['dists']
            row['min_delta'] = float(trace['delta'].min())
            row['max_delta'] = float(trace['delta'].max())
            candidates.append(row)
    if not candidates:
        fallback = exp.match('global_fallback', 'uniform', None)
        fallback['perception'] = args.lpips_weight * fallback['lpips'] + args.dists_weight * fallback['dists']
        fallback['feasible_scales'] = 0
        return fallback, []
    best = min(candidates, key=lambda r: (r['perception'], abs(r['byte_error']), abs(r['scale_q8'])))
    best['feasible_scales'] = len(candidates)
    return best, candidates


def symbol_flip_stats(native_symbols, spatial_symbols):
    n_cat = torch.cat([t.detach().cpu().flatten() for t in native_symbols])
    s_cat = torch.cat([t.detach().cpu().flatten() for t in spatial_symbols])
    if n_cat.shape != s_cat.shape:
        raise RuntimeError('符号张量尺寸不一致')
    changed = (n_cat != s_cat)
    nz_mask = (n_cat != 0)
    z_mask = ~nz_mask
    return {
        'total_symbols': int(n_cat.numel()),
        'symbol_flip_rate': float(changed.float().mean()),
        'native_nonzero_rate': float(nz_mask.float().mean()),
        'nonzero_symbol_flip_rate': float(changed[nz_mask].float().mean()) if nz_mask.any() else 0.0,
        'zero_to_nonzero_rate': float(changed[z_mask].float().mean()) if z_mask.any() else 0.0,
        'mean_abs_symbol_diff': float((s_cat.float() - n_cat.float()).abs().mean()),
    }


def average_rows(rows):
    keys = ('actual_bytes', 'bpp', 'y_bytes', 'z_bytes', 'header_bytes', 'byte_error',
            'lpips', 'dists', 'ms_ssim', 'psnr_db')
    out = {k: float(statistics.mean(r[k] for r in rows)) for k in keys}
    out['byte_error'] = int(round(out['byte_error']))
    return out


def paired_all(rows, left, right, tolerance):
    """兼容浮点平均字节的配对比较（同时记录排除图数）。"""
    matches = [r for r in rows if abs(r[left]['actual_bytes'] - r[right]['actual_bytes']) <= tolerance]
    result = {'n': len(matches), 'excluded': [r['image'] for r in rows if r not in matches]}
    if not matches:
        return result
    rng = np.random.default_rng(281)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest', 'oracle-dir', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=1.8)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--lpips-weight', type=float, default=1.)
    parser.add_argument('--dists-weight', type=float, default=.5)
    parser.add_argument('--num-draws', type=int, default=3)
    parser.add_argument('--max-global-scale', type=int, default=24)
    args = parser.parse_args()

    if args.output.exists() or args.num_draws < 1:
        parser.error('输出目录已存在或参数不合法')
    recipe = json.loads((args.oracle_dir / 'config.json').read_text())
    if recipe['checkpoint_lambda'] != args.checkpoint_lambda or recipe['manifest_sha256'] != base.sha256(args.manifest):
        parser.error('oracle-dir 与指定档位或划分清单不一致')

    splits, model, device, metrics, lut, weights = free.prepare(args)
    args.output.mkdir(parents=True, exist_ok=False)
    base.save_json(args.output / 'config.json', {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'manifest_sha256': base.sha256(args.manifest),
        'weights': weights,
        'oracle_source': str(args.oracle_dir),
        'device': torch.cuda.get_device_name(),
    })

    rows = []
    for record in splits['calibration']:
        if record['name'] not in free.ORACLE_IMAGES:
            continue
        stem = Path(record['name']).stem
        src_dir = args.oracle_dir / stem
        src_result = json.loads((src_dir / 'result.json').read_text())
        best_restart = src_result['best_restart']
        u_np = np.load(src_dir / f'oracle_{best_restart}.npy', allow_pickle=False)
        grid_path = src_dir / f'oracle_{best_restart}_grid.npy'
        grid_t = torch.from_numpy(np.load(grid_path, allow_pickle=False)).to(device).float() if grid_path.is_file() else None
        u_t = free.centered(torch.from_numpy(u_np).to(device).float())
        u_std = float(u_t.std())

        exp = free.ImageExperiment(args, model, device, metrics, lut, record)

        # 校验 dequant_only 在 delta=1 时与 native RGB8 完全一致
        unit_check, unit_rgb = run_dequant_only(exp, torch.ones_like(u_t))
        if not torch.equal((free.rgb01(unit_rgb) * 255 + .5).byte(), (free.rgb01(exp.native_rgb) * 255 + .5).byte()):
            raise RuntimeError(f'{exp.name}: Dequant-only 单位步长未复现原版 RGB8')

        # 1) uniform & 2) global_oracle
        uniform_row = exp.match('uniform', 'uniform', None)
        global_best, global_cands = run_global_oracle(exp, max_scale=args.max_global_scale)

        # 3) spatial_oracle（重编码校验 + 获取符号与熵图）
        spatial_row = exp.match('spatial_oracle', 'oracle', u_t)
        sp_data, sp_trace = exp.encode('oracle', u_t, spatial_row['scale_q8'])
        # 额外拿一次真实 proxy_entropy（oracle 走 uniform 路径所以 proxy=0，必须单独算真实 H）
        _, h_trace = exp.encode('h', free.FreeHead(model.codec_model.hyper_dec.feat_in[0].out_channels).to(device).eval(), 0)
        pearson_h, spearman_h = pearson_spearman(u_t.cpu().numpy(), h_trace['proxy'].cpu().numpy())
        flips = symbol_flip_stats(exp.native_trace['symbols'], sp_trace['symbols'])
        bf16_delta = sp_trace['delta'].to(torch.bfloat16)
        unique_deltas = int(torch.unique(bf16_delta.float()).numel())
        bf16_active_frac = float((torch.exp2(u_t).to(torch.bfloat16) != 1.0).float().mean())

        # 4) shuffled_oracle (K draws)
        shuf_rows = []
        for k in range(args.num_draws):
            u_shuf = shuffle_map(u_t, grid_t, seed=28000 + int(stem) * 10 + k)
            r = exp.match(f'shuffled_{k}', 'oracle', u_shuf)
            r['perception'] = args.lpips_weight * r['lpips'] + args.dists_weight * r['dists']
            shuf_rows.append(r)
        shuf_mean = average_rows(shuf_rows)
        shuf_best = min(shuf_rows, key=lambda r: (max(0, abs(r['byte_error']) - args.byte_tolerance), r['perception']))

        # 5) random_smooth (K draws, matched std on 8×8 grid)
        rand_rows = []
        for k in range(args.num_draws):
            u_rand = random_smooth_map(u_std, u_t.shape, device, seed=28500 + int(stem) * 10 + k, grid=8)
            r = exp.match(f'random_smooth_{k}', 'oracle', u_rand)
            r['perception'] = args.lpips_weight * r['lpips'] + args.dists_weight * r['dists']
            rand_rows.append(r)
        rand_mean = average_rows(rand_rows)
        rand_best = min(rand_rows, key=lambda r: (max(0, abs(r['byte_error']) - args.byte_tolerance), r['perception']))

        # 6) dequant_only (纯零均值空间图 & 含全局 scale_q8 完整图)
        dq_unit, _ = run_dequant_only(exp, torch.exp2(u_t))
        dq_full, _ = run_dequant_only(exp, torch.exp2(u_t + spatial_row['scale_q8'] / 256))

        row = {
            'image': exp.name,
            'oracle_best_restart': best_restart,
            'oracle_has_8x8_grid': grid_t is not None,
            'std_log2_step': u_std,
            'corr_oracle_entropy_pearson': pearson_h,
            'corr_oracle_entropy_spearman': spearman_h,
            'bf16_unique_deltas': unique_deltas,
            'bf16_spatial_active_frac': bf16_active_frac,
            'symbol_flips': flips,
            'native': exp.native_row,
            'uniform': uniform_row,
            'global_oracle': global_best,
            'global_candidates_count': len(global_cands),
            'spatial_oracle': spatial_row,
            'shuffled_mean': shuf_mean,
            'shuffled_best': shuf_best,
            'random_smooth_mean': rand_mean,
            'random_smooth_best': rand_best,
            'dequant_only_unit': dq_unit,
            'dequant_only_full': dq_full,
        }
        base.save_json(exp.out / 'mechanism.json', row)
        rows.append(row)
        print(json.dumps({
            'image': exp.name,
            'std_log2': round(u_std, 4),
            'corr_H_spearman': round(spearman_h, 4),
            'flip_rate': round(flips['symbol_flip_rate'], 4),
            'uniq_bf16': unique_deltas,
            'lpips': {k: round(row[k]['lpips'], 5) for k in ('native', 'global_oracle', 'spatial_oracle', 'shuffled_mean', 'random_smooth_mean', 'dequant_only_unit', 'dequant_only_full')},
            'dists': {k: round(row[k]['dists'], 5) for k in ('native', 'global_oracle', 'spatial_oracle', 'shuffled_mean', 'random_smooth_mean', 'dequant_only_unit', 'dequant_only_full')},
        }), flush=True)

    arms = ('native', 'uniform', 'global_oracle', 'spatial_oracle', 'shuffled_mean', 'shuffled_best',
            'random_smooth_mean', 'random_smooth_best', 'dequant_only_unit', 'dequant_only_full')
    means = {
        arm: {k: float(statistics.mean(r[arm][k] for r in rows))
              for k in ('actual_bytes', 'bpp', 'y_bytes', 'z_bytes', 'header_bytes', 'lpips', 'dists', 'ms_ssim', 'psnr_db')}
        for arm in arms
    }
    diagnostics = {
        'mean_std_log2_step': float(statistics.mean(r['std_log2_step'] for r in rows)),
        'mean_corr_H_pearson': float(statistics.mean(r['corr_oracle_entropy_pearson'] for r in rows)),
        'mean_corr_H_spearman': float(statistics.mean(r['corr_oracle_entropy_spearman'] for r in rows)),
        'mean_bf16_unique_deltas': float(statistics.mean(r['bf16_unique_deltas'] for r in rows)),
        'mean_bf16_spatial_active_frac': float(statistics.mean(r['bf16_spatial_active_frac'] for r in rows)),
        'mean_symbol_flip_rate': float(statistics.mean(r['symbol_flips']['symbol_flip_rate'] for r in rows)),
        'mean_nonzero_symbol_flip_rate': float(statistics.mean(r['symbol_flips']['nonzero_symbol_flip_rate'] for r in rows)),
        'mean_zero_to_nonzero_rate': float(statistics.mean(r['symbol_flips']['zero_to_nonzero_rate'] for r in rows)),
    }
    pairs = [
        ('spatial_oracle', 'native'),
        ('spatial_oracle', 'uniform'),
        ('spatial_oracle', 'global_oracle'),
        ('spatial_oracle', 'shuffled_mean'),
        ('spatial_oracle', 'shuffled_best'),
        ('spatial_oracle', 'random_smooth_mean'),
        ('spatial_oracle', 'random_smooth_best'),
        ('global_oracle', 'native'),
        ('dequant_only_unit', 'native'),
        ('dequant_only_full', 'native'),
        ('spatial_oracle', 'dequant_only_unit'),
        ('spatial_oracle', 'dequant_only_full'),
    ]
    paired_results = {f'{a}__{b}': paired_all(rows, a, b, args.byte_tolerance) for a, b in pairs}
    summary = {'means': means, 'diagnostics': diagnostics, 'paired': paired_results, 'images': [r['image'] for r in rows]}
    base.save_json(args.output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
