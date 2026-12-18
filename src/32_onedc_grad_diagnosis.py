#!/usr/bin/env python3
"""第 32A 阶段（修正版）：64 维真实硬量化有限差分 vs STE / 对偶 STE 梯度一致性与单步真实下降诊断。

纳入审核意见后的 5 项严格控制：
1. u=0 一致性自检：校验 codec.training=False 硬量化前向与 native 真实解码结果对齐，并在最终单步检验中
   同时报告基于真实落盘文件字节数与 RGB8 计算的真实率失真目标 rd_stream。
2. 统一损失权重公平对照：所有代理梯度均在相同 (lpips_w=1.0, dists_w=1.0, rate_w=λ) 下比较
   （同时额外保留旧版 1.0:0.5 的 ste_soft_legacy 作为历史对照，零额外前向开销）。
3. 双协议单步检验：每个负梯度方向同时评估 0B（固定 s=0，直接验证原目标 J(u,0) 下降）与
   2B（严格等字节匹配，验证真实等码率收益 J(u,s*(u))）。
4. 多步长幅度扫描：--step-stds 默认 0.005,0.015,0.025（无需重算有限差分），排除单步过冲假阴性。
5. 完整留档：逐图保存 grads.npz（全部原始 8×8 梯度与拆项梯度）以及零均值投影后的梯度 L2 范数。
"""

import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F


def load_sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f'缺少依赖脚本: {filename}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s31 = load_sibling('aligned31', '31_onedc_objective_aligned.py')
v2, free, base = s31.v2, s31.free, s31.base


def expand8(grid, size=None):
    """Expand the /64 semantic grid to the /16 latent; 8×8 still maps to 32×32."""
    if size is None:
        size = (grid.shape[-2] * 4, grid.shape[-1] * 4)
    return free.centered(F.interpolate(grid.float(), size=size, mode='bilinear', align_corners=False))


def proj_zero_mean(vec):
    t = vec.detach().float().flatten()
    return t - t.mean()


def grad_norm(vec):
    return float(proj_zero_mean(vec).norm())


def cosine(a, b):
    va, vb = proj_zero_mean(a), proj_zero_mean(b)
    na, nb = float(va.norm()), float(vb.norm())
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(torch.dot(va, vb) / (na * nb))


def normalize_to_std(grid, target_std, size=None):
    g = grid.detach().float()
    g = g - g.mean(dim=(-2, -1), keepdim=True)
    up = expand8(g, size)
    cur = float(up.std(unbiased=False))
    if cur <= 0.0 or target_std <= 0.0:
        return torch.zeros_like(up)
    return up * (target_std / cur)


def stream_rd(args, row):
    """基于真实落盘字节数与 RGB8 感知指标计算真实码流率失真目标。"""
    if 'y_bpp' in row:
        y_bpp = row['y_bpp']
    elif 'valid_pixels' in row:
        y_bpp = 8.0 * row['y_bytes'] / row['valid_pixels']
    else:
        # Earlier result files have only the total bpp and byte counts.
        y_bpp = row['bpp'] * row['y_bytes'] / row['actual_bytes']
    return {
        'rd_stream_y': float(args.lpips_weight * row['lpips'] + args.dists_weight * row['dists'] + args.rate_weight * y_bpp),
        'rd_stream_total': float(args.lpips_weight * row['lpips'] + args.dists_weight * row['dists'] + args.rate_weight * row['bpp']),
    }


@torch.no_grad()
def eval_real_hard_objective(args, model, metrics, lut, ref, source, grid, return_rgb=False):
    """在 codec.training=False 下执行 100% 真实硬量化 (torch.round) + 真实离散码率前向。"""
    latent, analysis = source
    codec = model.codec_model
    t = torch.full((1,), model.conditioning_timestep, dtype=torch.long, device=ref.device)
    u32 = expand8(grid, analysis[0].shape[-2:])
    alloc = free.Allocation(codec, lut, 'oracle', u32)
    with patch.object(codec, 'training', False), \
         patch.object(codec.enc, 'forward', return_value=analysis), \
         alloc.attach(), model.network_context_manager:
        x0, enc = free.forward_valid(model, ref, latent, t)
    rgb = free.rgb01(model.vae_decode_image(x0.float())[..., :ref.shape[-2], :ref.shape[-1]])
    target = free.rgb01(ref)
    lp = float(metrics['lpips'](rgb, target).mean())
    di = float(metrics['dists'](rgb, target).mean())
    rt = float(enc['bpp_hard_y'])
    total = args.lpips_weight * lp + args.dists_weight * di + args.rate_weight * rt
    out = {'total': total, 'lpips': lp, 'dists': di, 'rate': rt}
    if return_rgb:
        out['rgb'] = rgb
    return out


def compute_ste_grid_grads(args, model, metrics, lut, ref, source, *,
                           rate_mode, distortion_mode):
    """在 u_grid=0 处计算 8×8 网格上的拆项梯度，并用统一权重组合总梯度。"""
    grid = torch.zeros((1, 1, 8, 8), device=ref.device, dtype=torch.float32, requires_grad=True)
    u32 = expand8(grid, source[1][0].shape[-2:])
    real_rate = (rate_mode == 'ste_real')
    padded = free.padded_for(model.codec_model, ref)
    if padded is not ref:
        height, width = ref.shape[-2:]
        metrics = {key: (lambda rgb, target, metric=metric:
                         metric(rgb[..., :height, :width], target[..., :height, :width]))
                   for key, metric in metrics.items()}

    _p1, lp_p, di_p, enc_p, _a1 = s31.forward_one_pass(
        model, metrics, lut, padded, source, 'oracle', u32, error_sign=1.0, real_ste_rate=real_rate)
    if distortion_mode == 'antithetic':
        _p2, lp_m, di_m, _e2, _a2 = s31.forward_one_pass(
            model, metrics, lut, padded, source, 'oracle', u32, error_sign=-1.0, real_ste_rate=real_rate)
        lp, di = 0.5 * (lp_p + lp_m), 0.5 * (di_p + di_m)
    else:
        lp, di = lp_p, di_p
    rt = enc_p['bpp_y']
    if padded is not ref:
        rt = rt * (padded.shape[-2] * padded.shape[-1] / (height * width))

    g_lp = torch.autograd.grad(lp, grid, retain_graph=True)[0].detach()
    g_di = torch.autograd.grad(di, grid, retain_graph=True)[0].detach()
    g_rt = torch.autograd.grad(rt, grid, retain_graph=False)[0].detach()
    g_tot = args.lpips_weight * g_lp + args.dists_weight * g_di + args.rate_weight * g_rt
    out = {'total': g_tot, 'lpips': g_lp, 'dists': g_di, 'rate': g_rt}
    if rate_mode == 'uniform_soft' and distortion_mode == 'ste':
        # 零额外开销顺带保留旧版 Stage 23/27/30 的 1.0:0.5 权重组合做历史对照。
        out['total_legacy'] = 1.0 * g_lp + 0.5 * g_di + args.rate_weight * g_rt
    return out


@torch.no_grad()
def compute_fd_grid_grads(args, model, metrics, lut, ref, source, eps):
    """逐坐标 64 维真实硬量化中心有限差分（128 次 no_grad 前向/图）。"""
    g = {k: torch.zeros((1, 1, 8, 8), device=ref.device, dtype=torch.float32)
         for k in ('total', 'lpips', 'dists', 'rate')}
    nonzero_cells = 0
    for idx in range(64):
        r, c = divmod(idx, 8)
        gp = torch.zeros((1, 1, 8, 8), device=ref.device, dtype=torch.float32)
        gm = torch.zeros((1, 1, 8, 8), device=ref.device, dtype=torch.float32)
        gp[0, 0, r, c] = eps
        gm[0, 0, r, c] = -eps
        vp = eval_real_hard_objective(args, model, metrics, lut, ref, source, gp)
        vm = eval_real_hard_objective(args, model, metrics, lut, ref, source, gm)
        if vp['total'] != vm['total']:
            nonzero_cells += 1
        for k in g:
            g[k][0, 0, r, c] = (vp[k] - vm[k]) / (2.0 * eps)
    return g, nonzero_cells / 64.0


def run_part_a(args, prepared):
    splits, model, device, metrics, lut, _ = prepared
    out_dir = args.output / 'grad_diagnosis'
    out_dir.mkdir(parents=True, exist_ok=False)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    eps_list = [float(x) for x in args.fd_eps.split(',') if x.strip()]
    step_stds = [float(x) for x in args.step_stds.split(',') if x.strip()]
    ref_eps = eps_list[-1]

    selected_images = list(free.ORACLE_IMAGES)[:args.max_images]
    rows = []
    for record in splits['calibration']:
        if record['name'] not in selected_images:
            continue
        t0 = time.perf_counter()
        stem = Path(record['name']).stem
        exp = free.ImageExperiment(sub_args, model, device, metrics, lut, record)

        # 0) u=0 硬量化前向 vs native 真实解码一致性自检
        zero_grid = torch.zeros((1, 1, 8, 8), device=device, dtype=torch.float32)
        u0_hard = eval_real_hard_objective(args, model, metrics, lut, exp.ref, exp.source, zero_grid, return_rgb=True)
        nat_rgb01 = free.rgb01(exp.native_rgb)
        u0_check = {
            'rgb_max_abs': float((u0_hard['rgb'] - nat_rgb01).abs().max()),
            'rgb8_exact': bool(torch.equal((u0_hard['rgb'] * 255 + .5).byte(), (nat_rgb01 * 255 + .5).byte())),
            'lpips_float_vs_rgb8_diff': float(u0_hard['lpips'] - exp.native_row['lpips']),
            'dists_float_vs_rgb8_diff': float(u0_hard['dists'] - exp.native_row['dists']),
            'bpp_hard_y': float(u0_hard['rate']),
            'actual_y_bpp': float(exp.native_row['y_bpp']),
        }

        # 1) 三种 STE 代理梯度（统一 1:1 感知权重 + 额外记录旧版 1.0:0.5）
        g_ste_soft = compute_ste_grid_grads(
            args, model, metrics, lut, exp.ref, exp.source, rate_mode='uniform_soft', distortion_mode='ste')
        g_ste_real = compute_ste_grid_grads(
            args, model, metrics, lut, exp.ref, exp.source, rate_mode='ste_real', distortion_mode='ste')
        g_anti_real = compute_ste_grid_grads(
            args, model, metrics, lut, exp.ref, exp.source, rate_mode='ste_real', distortion_mode='antithetic')

        # 2) 真实硬量化 64 维有限差分梯度
        fd_map, fd_active = {}, {}
        for eps in eps_list:
            fd_g, nz_frac = compute_fd_grid_grads(args, model, metrics, lut, exp.ref, exp.source, eps)
            fd_map[eps] = fd_g
            fd_active[f'eps_{eps:g}'] = nz_frac

        # 3) 可选加载 Stage 26 收敛 Oracle 8×8 网格
        oracle_grid = None
        if args.oracle_dir:
            src_dir = args.oracle_dir / stem
            src_res = json.loads((src_dir / 'result.json').read_text())
            gpath = src_dir / f"oracle_{src_res['best_restart']}_grid.npy"
            if gpath.is_file():
                oracle_grid = torch.from_numpy(np.load(gpath, allow_pickle=False)).to(device).float()

        # 保存原始 8×8 梯度数组，便于后续离线分析无需重跑
        npz_payload = {
            'g_ste_soft_total': g_ste_soft['total'].cpu().numpy(),
            'g_ste_soft_legacy': g_ste_soft['total_legacy'].cpu().numpy(),
            'g_ste_soft_rate': g_ste_soft['rate'].cpu().numpy(),
            'g_ste_real_total': g_ste_real['total'].cpu().numpy(),
            'g_ste_real_lpips': g_ste_real['lpips'].cpu().numpy(),
            'g_ste_real_dists': g_ste_real['dists'].cpu().numpy(),
            'g_ste_real_rate': g_ste_real['rate'].cpu().numpy(),
            'g_anti_real_total': g_anti_real['total'].cpu().numpy(),
            'g_anti_real_lpips': g_anti_real['lpips'].cpu().numpy(),
            'g_anti_real_dists': g_anti_real['dists'].cpu().numpy(),
        }
        for eps in eps_list:
            for k in ('total', 'lpips', 'dists', 'rate'):
                npz_payload[f'g_fd_{eps:g}_{k}'] = fd_map[eps][k].cpu().numpy()
        if oracle_grid is not None:
            npz_payload['oracle_grid'] = oracle_grid.cpu().numpy()
        np.savez(exp.out / 'grads.npz', **npz_payload)

        # 4) 零均值梯度范数与余弦相似度
        g_ref = fd_map[ref_eps]
        norms = {
            'ste_soft_aligned_total': grad_norm(g_ste_soft['total']),
            'ste_soft_legacy_total': grad_norm(g_ste_soft['total_legacy']),
            'ste_real_total': grad_norm(g_ste_real['total']),
            'anti_real_total': grad_norm(g_anti_real['total']),
            'ste_real_lpips': grad_norm(g_ste_real['lpips']),
            'ste_real_dists': grad_norm(g_ste_real['dists']),
            'ste_real_rate': grad_norm(g_ste_real['rate']),
            'ste_soft_rate': grad_norm(g_ste_soft['rate']),
            'anti_real_lpips': grad_norm(g_anti_real['lpips']),
            'anti_real_dists': grad_norm(g_anti_real['dists']),
        }
        for eps in eps_list:
            for k in ('total', 'lpips', 'dists', 'rate'):
                norms[f'fd_{eps:g}_{k}'] = grad_norm(fd_map[eps][k])

        cos_stats = {
            'ste_soft_aligned__fd_ref_total': cosine(g_ste_soft['total'], g_ref['total']),
            'ste_soft_legacy__fd_ref_total': cosine(g_ste_soft['total_legacy'], g_ref['total']),
            'ste_real__fd_ref_total': cosine(g_ste_real['total'], g_ref['total']),
            'anti_real__fd_ref_total': cosine(g_anti_real['total'], g_ref['total']),
            'ste_real__fd_ref_lpips': cosine(g_ste_real['lpips'], g_ref['lpips']),
            'ste_real__fd_ref_dists': cosine(g_ste_real['dists'], g_ref['dists']),
            'ste_real__fd_ref_rate': cosine(g_ste_real['rate'], g_ref['rate']),
            'ste_soft__fd_ref_rate': cosine(g_ste_soft['rate'], g_ref['rate']),
            'anti_real__fd_ref_lpips': cosine(g_anti_real['lpips'], g_ref['lpips']),
            'anti_real__fd_ref_dists': cosine(g_anti_real['dists'], g_ref['dists']),
            'ste_real__anti_real_total': cosine(g_ste_real['total'], g_anti_real['total']),
        }
        if len(eps_list) >= 2:
            cos_stats['fd_small__fd_ref_total'] = cosine(fd_map[eps_list[0]]['total'], g_ref['total'])
            cos_stats['fd_small__fd_ref_lpips'] = cosine(fd_map[eps_list[0]]['lpips'], g_ref['lpips'])
            cos_stats['fd_small__fd_ref_dists'] = cosine(fd_map[eps_list[0]]['dists'], g_ref['dists'])
            cos_stats['fd_small__fd_ref_rate'] = cosine(fd_map[eps_list[0]]['rate'], g_ref['rate'])
        if oracle_grid is not None:
            cos_stats['neg_fd_ref__oracle'] = cosine(-g_ref['total'], oracle_grid)
            cos_stats['neg_ste_soft_aligned__oracle'] = cosine(-g_ste_soft['total'], oracle_grid)
            cos_stats['neg_ste_real__oracle'] = cosine(-g_ste_real['total'], oracle_grid)
            cos_stats['neg_anti_real__oracle'] = cosine(-g_anti_real['total'], oracle_grid)

        # 5) 多幅度 (0.005 / 0.015 / 0.025) × 双协议 (0B 固定 s=0 与 2B 严格等字节) 单步真实下降检验
        rng = torch.Generator().manual_seed(32000 + int(stem))
        rand_grid = torch.randn((1, 1, 8, 8), generator=rng).to(device)
        directions = {
            'ste_soft': -g_ste_soft['total'],
            'ste_real': -g_ste_real['total'],
            'anti_real': -g_anti_real['total'],
            'random': rand_grid,
        }
        for eps in eps_list:
            directions[f'fd_{eps:g}'] = -fd_map[eps]['total']

        nat_row = {**exp.native_row, **stream_rd(args, exp.native_row)}
        u0_row = s31.measure_compact(exp, 'uniform_0', 'uniform', None, 0)
        u0_row.update(stream_rd(args, u0_row))
        u2_row = s31.measure_compact(exp, 'uniform_2', 'uniform', None, 2)
        u2_row.update(stream_rd(args, u2_row))

        row = {
            'image': exp.name,
            'elapsed_sec': round(time.perf_counter() - t0, 2),
            'u0_consistency': u0_check,
            'fd_nonzero_cell_frac': fd_active,
            'grad_norms': norms,
            'cosines': cos_stats,
            'native': nat_row,
            'uniform_0': u0_row,
            'uniform_2': u2_row,
        }
        for s_val in step_stds:
            s_tag = f's{int(round(s_val * 1000)):03d}'
            for dname, dgrid in directions.items():
                u32 = normalize_to_std(dgrid, s_val, exp.source[1][0].shape[-2:])
                for ov in (0, 2):
                    lbl = f'{dname}_{s_tag}_{ov}B'
                    res = s31.measure_compact(exp, lbl, 'oracle', u32, ov)
                    res.update(stream_rd(args, res))
                    row[lbl] = res

        row['elapsed_sec'] = round(time.perf_counter() - t0, 2)
        s31.save_atomic(exp.out / 'diagnosis.json', row)
        rows.append(row)

        ref_s_tag = f's{int(round(step_stds[-1] * 1000)):03d}'
        print(
            f"[32A] {exp.name} ({row['elapsed_sec']}s) u0_rgb8={u0_check['rgb8_exact']} | "
            f"cos(soft,fd)={cos_stats['ste_soft_aligned__fd_ref_total']:+.3f} "
            f"cos(ste,fd)={cos_stats['ste_real__fd_ref_total']:+.3f} "
            f"cos(anti,fd)={cos_stats['anti_real__fd_ref_total']:+.3f} "
            f"cos(lp)={cos_stats['ste_real__fd_ref_lpips']:+.3f} "
            f"cos(rt)={cos_stats['ste_real__fd_ref_rate']:+.3f} | "
            f"2B rd_y: nat={row['native']['rd_stream_y']:.5f} "
            f"ste={row[f'ste_real_{ref_s_tag}_2B']['rd_stream_y']:.5f} "
            f"fd={row[f'fd_{ref_eps:g}_{ref_s_tag}_2B']['rd_stream_y']:.5f}",
            flush=True,
        )

    # 汇总
    cos_keys = list(rows[0]['cosines'].keys())
    norm_keys = list(rows[0]['grad_norms'].keys())
    mean_cos = {k: float(statistics.mean(r['cosines'][k] for r in rows)) for k in cos_keys}
    mean_abs_cos = {k: float(statistics.mean(abs(r['cosines'][k]) for r in rows)) for k in cos_keys}
    mean_norms = {k: float(statistics.mean(r['grad_norms'][k] for r in rows)) for k in norm_keys}
    mean_fd_active = {k: float(statistics.mean(r['fd_nonzero_cell_frac'][k] for r in rows)) for k in rows[0]['fd_nonzero_cell_frac']}

    dir_names = ['ste_soft', 'ste_real', 'anti_real', *[f'fd_{e:g}' for e in eps_list], 'random']
    all_labels = ['native', 'uniform_0', 'uniform_2']
    for s_val in step_stds:
        s_tag = f's{int(round(s_val * 1000)):03d}'
        for dname in dir_names:
            for ov in (0, 2):
                all_labels.append(f'{dname}_{s_tag}_{ov}B')

    means = {
        lbl: {k: float(statistics.mean(r[lbl][k] for r in rows))
              for k in ('actual_bytes', 'y_bytes', 'lpips', 'dists', 'ms_ssim', 'psnr_db', 'rd_stream_y', 'rd_stream_total')}
        for lbl in all_labels
    }
    paired = {}
    for s_val in step_stds:
        s_tag = f's{int(round(s_val * 1000)):03d}'
        ref_fd_0 = f'fd_{ref_eps:g}_{s_tag}_0B'
        ref_fd_2 = f'fd_{ref_eps:g}_{s_tag}_2B'
        for dname in dir_names:
            l0, l2 = f'{dname}_{s_tag}_0B', f'{dname}_{s_tag}_2B'
            paired[f'{l0}__native'] = s31.paired_full(rows, l0, 'native', None)
            paired[f'{l2}__native'] = s31.paired_full(rows, l2, 'native', args.byte_tolerance)
            paired[f'{l2}__uniform_2'] = s31.paired_full(rows, l2, 'uniform_2', args.byte_tolerance)
        for other in ('ste_soft', 'ste_real', 'anti_real', 'random'):
            paired[f'{ref_fd_0}__{other}_{s_tag}_0B'] = s31.paired_full(rows, ref_fd_0, f'{other}_{s_tag}_0B', None)
            paired[f'{ref_fd_2}__{other}_{s_tag}_2B'] = s31.paired_full(rows, ref_fd_2, f'{other}_{s_tag}_2B', args.byte_tolerance)

    summary = {
        'fd_eps': eps_list,
        'step_stds': step_stds,
        'u0_rgb8_all_exact': all(r['u0_consistency']['rgb8_exact'] for r in rows),
        'mean_fd_nonzero_cell_frac': mean_fd_active,
        'mean_grad_norms': mean_norms,
        'mean_cosines': mean_cos,
        'mean_abs_cosines': mean_abs_cos,
        'means': means,
        'paired': paired,
        'images': [r['image'] for r in rows],
        'rows': rows,
    }
    s31.save_atomic(out_dir / 'summary.json', summary)
    return summary


def run_part_b_eval_antithetic(args, prepared):
    from safetensors.torch import load_file

    src = args.eval_antithetic_dir
    if not src or not src.is_dir():
        return None
    semantic_channels = prepared[1].codec_model.hyper_dec.feat_in[0].out_channels
    device = prepared[2]
    heads = {}
    for mode in ('hz', 'h_shuffled_z', 'h', 'z'):
        ckpt = src / f'{mode}.safetensors'
        if ckpt.is_file():
            net = s31.GainHead(semantic_channels, grid=8, alpha=8.0).to(device)
            net.load_state_dict(load_file(ckpt), strict=True)
            heads[mode] = net.eval()
    if not heads:
        return None
    print(f'[32B-eval] 补评已落盘的 antithetic 权重: {list(heads.keys())}', flush=True)
    return s31.eval_heads_compact(args, prepared, args.output / 'antithetic_saved_eval', heads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--oracle-dir', type=Path)
    parser.add_argument('--eval-antithetic-dir', type=Path)
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=1.8)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--lpips-weight', type=float, default=1.0)
    parser.add_argument('--dists-weight', type=float, default=1.0)
    parser.add_argument('--rate-weight', type=float)
    parser.add_argument('--fd-eps', type=str, default='0.015,0.03')
    parser.add_argument('--step-stds', type=str, default='0.005,0.015,0.025')
    parser.add_argument('--max-images', type=int, default=8)
    args = parser.parse_args()

    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if args.output.exists() or args.max_images < 1:
        parser.error('输出目录已存在或参数不合法')

    prepared = free.prepare(args)
    args.output.mkdir(parents=True, exist_ok=False)
    s31.save_atomic(args.output / 'config.json', {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'manifest_sha256': base.sha256(args.manifest),
        'device': torch.cuda.get_device_name(),
    })

    s_a = run_part_a(args, prepared)
    s_b = run_part_b_eval_antithetic(args, prepared)
    s31.save_atomic(args.output / 'summary.json', {
        'grad_diagnosis': {k: v for k, v in s_a.items() if k != 'rows'},
        'antithetic_saved_eval': None if s_b is None else {k: v for k, v in s_b.items() if k != 'rows'},
    })
    print('STAGE 32A COMPLETE', flush=True)


if __name__ == '__main__':
    main()
