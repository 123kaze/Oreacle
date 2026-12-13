#!/usr/bin/env python3
"""第 33 阶段（审核修订版）：受控空间打乱校验 + 因果先验/动作收益教师缓存 + 1/4/16 图容量与优化器诊断。

数据集严格隔离约定：
- DIV2K train（800 张）子集：Part B 教师生成、监督过拟合与在线 FD 过拟合。
- DIV2K dev-val（20 张，0831-0850）：Part A 空间结构消融与 Part B 开发集泛化检查。
- Kodak 24 / CLIC：严格封存为最终独立测试集，本脚本绝不触碰。

主要模块：
- Part A（--part a / all）：对已有检查点（upd0 / upd32 / upd64）做受控空间消融：
  native、uniform_2、pred（真实 hz 部署模式并校验 oracle 注入完全一致）、
  shuffle_raw、shuffle_std（匹配 32×32 上采样 std）、roll（保留局部平滑结构）、
  flip_h、flip_v、cross_image（跨图真实预测图）、neg；记录 8×8/32×32 std、TV 平滑度、
  相邻相关性及逐图字节误差分布。
- Part B（--part b / all）：
  1. 支持 zero-start 与 warm-start（从 Antithetic upd0 出发）生成 FD64 教师，执行真实 2B 步长搜索
     （teacher_fd64_fixed vs teacher_fd64_ls），并在 N=1 上运行多步无网络 Free-grid 64 迭代对照。
  2. 支持 --capture-actions 提取解码端因果概率先验 (h, z, mu0, sigma0, mu_causal, sigma_causal) 与
     特权诊断残差 residual0（校验编解码比特级一致），以及 64×2 完整分项动作收益（lpips/dists/rate），
     按样本原子落盘为可复用教师缓存（支持 --load-teacher-cache 与 --resume）。
  3. B1 容量消融（w32 / w64 / w128 同构 FreeHeadV2，仅改通道宽度）：统一用 oracle 接口公平评估，
     并单独校验真实 hz 端到端编解码回环一致；输出训练曲线、Map R²/MSE 及量化符号跨界 Precision/Recall/F1。
  4. B2 在线 FD 过拟合（支持 cold/warm 起点、阶段性真实 2B 检查点，以及 N=1 下 K16 vs Full-FD64 同算力对照）。
"""

import argparse
import importlib.util
import json
import math
from pathlib import Path
import statistics
import time
from unittest.mock import patch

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


def _load_s32b():
    """优先加载包含 Stage 33 底层接口的 32b_onedc_fd_pilot 模块。"""
    candidates = ['32b_onedc_fd_pilot.py', '32b_onedc_fd_pilot_v2.py']
    loaded = []
    for fname in candidates:
        if Path(__file__).with_name(fname).is_file():
            mod = load_sibling(f'pilot32b_{Path(fname).stem}', fname)
            loaded.append((fname, mod))
            if hasattr(mod, 'compute_fd64_with_actions') and hasattr(mod, 'extract_stage33_priors'):
                return mod
    if loaded:
        return loaded[0][1]
    raise ImportError('缺少 32b_onedc_fd_pilot.py')


s32b = _load_s32b()
assert hasattr(s32b, 'compute_fd64_at') and hasattr(s32b, 'verify_hz_extraction'), '需要审核修正版 32b_onedc_fd_pilot'
s32, s31, v2, free, fit, base, rate = (
    s32b.s32, s32b.s31, s32b.v2, s32b.free, s32b.fit, s32b.base, s32b.s31.rate
)


class ScalableGainHead(nn.Module):
    """同构容量对照头：直接复用 FreeHeadV2(grid=8)，仅改变通道宽度 width（32/64/128）。

    width=32 时与 s31.GainHead 结构、参数量（13,953）及 state_dict 键名 100% 一致，
    可同时用于统一 oracle 注入评价和真实 hz 端到端解码部署。
    """

    def __init__(self, semantic_channels, width=32, grid=8, alpha=8.0, clamp_val=0.5):
        super().__init__()
        self.width = int(width)
        self.head = v2.FreeHeadV2(semantic_channels, width=self.width, grid=grid)
        self.alpha = float(alpha)
        self.clamp_val = float(clamp_val)
        self.last_stats = {'raw_std': 0.0, 'offset_std': 0.0, 'bf16_active_frac': 0.0}

    def forward_grid8(self, h, z, mode='hz'):
        return s32b.head_grid8(self, h, z, mode=mode)

    def forward(self, h, z, mode='hz'):
        # 直接复用 forward_grid8 再上采样，从结构上保证训练网格与推理部署路径永不分叉（即使触发 clamp）
        grid8 = self.forward_grid8(h, z, mode=mode)
        out = s32.expand8(grid8)
        with torch.no_grad():
            bf16_d = torch.exp2(out.float()).to(torch.bfloat16)
            self.last_stats = {
                'raw_std': float(grid8.std(unbiased=False) / max(self.alpha, 1e-8)),
                'offset_std': float(out.std(unbiased=False)),
                'offset_max_abs': float(out.abs().max()),
                'bf16_active_frac': float((bf16_d != 1.0).float().mean()),
            }
        return out


class CropExperiment(free.ImageExperiment):
    """与 ImageExperiment 完全等价的训练裁块真实码流封装（完整记录 native_trace，避免 object.__new__ 缺字段）。"""

    @torch.no_grad()
    def __init__(self, args, model, metrics, lut, ref, source, out_dir, name):
        self.args = args
        self.model = model
        self.metrics = metrics
        self.lut = lut
        self.codec = model.codec_model
        self.ref = ref
        self.source = source
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.native_trace = {}

        original = self.codec.compress_four_part_prior

        def record_native(*positional, **kwargs):
            result = original(*positional, **kwargs)
            self.native_trace.update(
                y_hat=result[-1],
                symbols=result[:4],
                indexes=[self.codec.gaussian_encoder.build_indexes(s) for s in result[4:8]],
            )
            return result

        with patch.object(self.codec, 'compress_four_part_prior', new=record_native), \
             patch.object(self.codec.enc, 'forward', return_value=self.source[1]), \
             model.network_context_manager:
            self.native, _ = self.codec.encode(self.ref, self.source[0], 512, 512)
        (self.out / 'native.bin').write_bytes(self.native)
        self.target = len(self.native)
        self.native_rgb = model.decode(stream=self.native)
        self.native_row = self.score(self.native_rgb, self.native, 0)
        self.native_row.update(s32.stream_rd(args, self.native_row))


# ------------------------- 空间变换与控制图诊断工具 -------------------------

def normalize_grid8_to_up_std(grid8, target_std):
    """将 8×8 网格零均值化并缩放，使其双线性上采样至 32×32 后的标准差精确等于 target_std。"""
    g = grid8.detach().float()
    g = g - g.mean(dim=(-2, -1), keepdim=True)
    cur = float(s32.expand8(g).std(unbiased=False))
    if cur <= 0.0 or target_std <= 0.0:
        return torch.zeros_like(g)
    return g * (target_std / cur)


def shuffle_grid8(grid8, seed):
    """原地随机打乱 8×8 输出图空间位置（保留 8×8 数值集合，但会改变双线性上采样后的 std 与 TV）。"""
    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(64, generator=rng).to(grid8.device)
    shuf = grid8.flatten(2).index_select(2, perm).reshape_as(grid8)
    return shuf - shuf.mean(dim=(-2, -1), keepdim=True)


def shuffle_grid8_std_matched(grid8, seed):
    """随机打乱 8×8 网格后重标定，使其双线性上采样到 32×32 后的标准差与原图严格一致。"""
    target_std = float(s32.expand8(grid8).std(unbiased=False))
    shuf = shuffle_grid8(grid8, seed)
    return normalize_grid8_to_up_std(shuf, target_std)


def roll_grid8(grid8, shift_y, shift_x):
    """8×8 循环平移：基本保留局部邻域平滑结构与上采样强度，仅破坏与图像内容的对应。"""
    rolled = torch.roll(grid8, shifts=(shift_y, shift_x), dims=(-2, -1))
    return rolled - rolled.mean(dim=(-2, -1), keepdim=True)


def flip_grid8(grid8, dim):
    """8×8 水平/垂直翻转：严格保留全部局部平滑度、TV 与数值分布，仅破坏空间对应。"""
    flipped = torch.flip(grid8, dims=(dim,))
    return flipped - flipped.mean(dim=(-2, -1), keepdim=True)


def map_stats(grid8):
    """记录 8×8 与 32×32 双线性上采样后的幅度、TV 平滑度、相邻相关性与 bf16 活跃率。"""
    g = grid8.detach().float()
    g = g - g.mean(dim=(-2, -1), keepdim=True)
    up = s32.expand8(g)
    tv_h = float((up[..., 1:, :] - up[..., :-1, :]).abs().mean())
    tv_w = float((up[..., :, 1:] - up[..., :, :-1]).abs().mean())
    pairs_a = torch.cat((up[..., :-1, :].flatten(), up[..., :, :-1].flatten()))
    pairs_b = torch.cat((up[..., 1:, :].flatten(), up[..., :, 1:].flatten()))
    va, vb = pairs_a - pairs_a.mean(), pairs_b - pairs_b.mean()
    denom = float(va.norm() * vb.norm())
    neighbor_corr = float(torch.dot(va, vb) / denom) if denom > 0 else 0.0
    bf16_act = float((torch.exp2(up).to(torch.bfloat16) != 1.0).float().mean())
    return {
        'std_8x8': float(g.std(unbiased=False)),
        'std_32x32': float(up.std(unbiased=False)),
        'tv_32x32': tv_h + tv_w,
        'neighbor_corr_32x32': neighbor_corr,
        'min_32x32': float(up.min()),
        'max_32x32': float(up.max()),
        'bf16_active_frac': bf16_act,
    }


def r2_and_cos(pred_grid, target_grid):
    p = s32.proj_zero_mean(pred_grid)
    t = s32.proj_zero_mean(target_grid)
    sse = float(((p - t) ** 2).sum())
    sst = float((t ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    cos = s32.cosine(pred_grid, target_grid)
    mse_8 = float(((p - t) ** 2).mean())
    up_p = s32.expand8(pred_grid.detach().float())
    up_t = s32.expand8(target_grid.detach().float())
    mse_32 = float(((up_p - up_t) ** 2).mean())
    return {'r2_8x8': r2, 'cos_8x8': cos, 'mse_8x8': mse_8, 'mse_32x32': mse_32}


def symbol_flip_diagnostics(native_syms, teacher_syms, student_syms):
    """计算学生与教师在真实硬量化整数符号上的对齐率与跨界翻转 Precision/Recall/F1。"""
    nat = torch.cat([t.detach().cpu().reshape(-1) for t in native_syms])
    tea = torch.cat([t.detach().cpu().reshape(-1) for t in teacher_syms])
    stu = torch.cat([t.detach().cpu().reshape(-1) for t in student_syms])
    total = int(nat.numel())
    t_flip = (tea != nat)
    s_flip = (stu != nat)
    loc_hit = t_flip & s_flip
    exact_hit = loc_hit & (stu == tea)
    n_t = int(t_flip.sum())
    n_s = int(s_flip.sum())
    n_loc = int(loc_hit.sum())
    n_exact = int(exact_hit.sum())
    prec = (n_exact / n_s) if n_s > 0 else (1.0 if n_t == 0 else 0.0)
    rec = (n_exact / n_t) if n_t > 0 else (1.0 if n_s == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        'symbol_agreement': float((stu == tea).float().mean()),
        'teacher_flip_rate': n_t / float(total),
        'student_flip_rate': n_s / float(total),
        'teacher_flip_count': n_t,
        'student_flip_count': n_s,
        'loc_flip_precision': (n_loc / n_s) if n_s > 0 else (1.0 if n_t == 0 else 0.0),
        'loc_flip_recall': (n_loc / n_t) if n_t > 0 else (1.0 if n_s == 0 else 0.0),
        'flip_precision': float(prec),
        'flip_recall': float(rec),
        'flip_f1': float(f1),
    }


def byte_error_summary(rows, label, tolerance):
    """汇总逐图真实字节误差（明确包含 2B 信令头），避免把均值接近误说成逐图严格等字节。"""
    errs = [int(r[label]['actual_bytes']) - int(r['native']['actual_bytes']) for r in rows]
    abs_errs = [abs(e) for e in errs]
    return {
        'overhead_included': True,
        'n_total': len(errs),
        'mean_actual_bytes': float(statistics.mean(r[label]['actual_bytes'] for r in rows)),
        'mean_native_bytes': float(statistics.mean(r['native']['actual_bytes'] for r in rows)),
        'mean_byte_err': float(statistics.mean(errs)),
        'mean_abs_byte_err': float(statistics.mean(abs_errs)),
        'max_abs_byte_err': int(max(abs_errs)) if abs_errs else 0,
        'n_exact': sum(e == 0 for e in errs),
        'n_over': sum(e > 0 for e in errs),
        'n_under': sum(e < 0 for e in errs),
        'n_within_tol': sum(a <= tolerance for a in abs_errs),
        'byte_tolerance': int(tolerance),
    }


def average_dict_rows(rows, keys=None):
    if not rows:
        return {}
    if keys is None:
        keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return {k: float(statistics.mean(r[k] for r in rows)) for k in keys if k in rows[0]}


def average_metric_rows(rows):
    keys = ('actual_bytes', 'y_bytes', 'byte_error', 'lpips', 'dists', 'ms_ssim', 'psnr_db',
            'rd_stream_y', 'rd_stream_total', 'effective_std', 'levels', 'active', 'symbol_change')
    return average_dict_rows(rows, keys)


@torch.no_grad()
def measure_compact_with_trace(args, exp, label, mode, head, overhead):
    """与 s31.measure_compact 完全一致的真实落盘 0B/2B 编码回环评估，同时返回 trace 供符号诊断。"""
    def encode_fn(scale):
        oq, trace = exp.encode(mode, head, scale)
        return s31.pack_compact(scale, oq[free.HEADER.size:], overhead), trace

    if overhead == 0:
        scale, trials = 0, 1
        data, trace = encode_fn(0)
    else:
        scale, (expected,), trials = rate.match_bytes(lambda s: encode_fn(s)[:1], exp.target)
        data, trace = encode_fn(scale)
        if expected != data:
            raise RuntimeError('重复编码结果不一致')

    path = exp.out / f'{label}.bin'
    path.write_bytes(data)
    parsed_scale, body = s31.unpack_compact(path.read_bytes(), overhead)
    if parsed_scale != scale:
        raise RuntimeError('紧凑头尺度回读不一致')
    alloc = free.Allocation(exp.codec, exp.lut, mode, head, parsed_scale)
    with alloc.attach():
        rgb = exp.model.decode(stream=body)
    rate.verify_trace(trace, alloc.prior.trace)
    row = exp.score(rgb, body, overhead)
    if path.stat().st_size != row['actual_bytes']:
        raise RuntimeError('落盘文件长度不符')
    if mode == 'uniform' and overhead == 0:
        if data != exp.native or not torch.equal(rgb, exp.native_rgb):
            raise RuntimeError('uniform 0B 未复现原版')
    delta = trace['delta'].float()
    ref_trace = trace if mode == 'uniform' else exp.encode('uniform', None, scale)[1]
    sym_changed = sum(int((a != b).sum()) for a, b in zip(trace['symbols'], ref_trace['symbols'], strict=True))
    sym_total = sum(a.numel() for a in trace['symbols'])
    row.update(
        scale_q8=scale,
        overhead=overhead,
        trials=trials,
        roundtrip_exact=True,
        effective_std=float(delta.log2().std(unbiased=False)),
        levels=int(delta.unique().numel()),
        active=float((delta != ref_trace['delta'].float()).float().mean()),
        symbol_change=sym_changed / sym_total,
    )
    row.update(s32.stream_rd(args, row))
    return row, trace


def assert_oracle_hz_equivalence(row_oracle, trace_oracle, row_hz, trace_hz, tag):
    """强断言：统一 oracle 注入评价与真实 hz 端到端部署在字节数、尺度、符号与感知指标上完全一致。"""
    if row_oracle['actual_bytes'] != row_hz['actual_bytes'] or row_oracle['scale_q8'] != row_hz['scale_q8']:
        raise RuntimeError(f'{tag}: oracle 与真实 hz 码流字节或尺度不一致！')
    for s_o, s_h in zip(trace_oracle['symbols'], trace_hz['symbols'], strict=True):
        if not torch.equal(s_o, s_h):
            raise RuntimeError(f'{tag}: oracle 与真实 hz 量化符号不一致！')
    if abs(row_oracle['lpips'] - row_hz['lpips']) > 1e-6 or abs(row_oracle['dists'] - row_hz['dists']) > 1e-6:
        raise RuntimeError(f'{tag}: oracle 与真实 hz 感知指标不一致！')


# ------------------------- Part A：受控空间结构消融 -------------------------

def run_part_a_shuffle(args, prepared):
    """Part A：在 DIV2K 开发验证集上对已有检查点做受控空间打乱、翻转、平移与跨图对照。"""
    from safetensors.torch import load_file

    splits, model, device, metrics, lut, _ = prepared
    ckpts = {}
    if args.ckpt_antithetic and args.ckpt_antithetic.is_file():
        ckpts['antithetic_upd0'] = args.ckpt_antithetic
    if args.ckpt_subcoord32 and args.ckpt_subcoord32.is_file():
        ckpts['subcoord_upd32'] = args.ckpt_subcoord32
    if args.ckpt_subcoord and args.ckpt_subcoord.is_file():
        ckpts['subcoord_upd64'] = args.ckpt_subcoord
    if not ckpts:
        print('[33A] 未提供有效检查点，跳过 Part A', flush=True)
        return None

    semantic_channels = model.codec_model.hyper_dec.feat_in[0].out_channels
    nets = {}
    for name, path in ckpts.items():
        # Part A 直接用原版 s31.GainHead 加载历史检查点，保证与 Stage 31/32B 推理路径 100% 一致
        net = s31.GainHead(semantic_channels, grid=8, alpha=8.0).to(device)
        net.load_state_dict(load_file(path), strict=True)
        nets[name] = net.eval()

    out_dir = args.output / 'part_a_output_shuffle'
    out_dir.mkdir(parents=True, exist_ok=args.resume)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    selected_records = [r for r in splits['calibration'] if r['name'] in free.HEAD_IMAGES]
    if args.dev_limit > 0:
        selected_records = selected_records[:args.dev_limit]
    expected_n = args.dev_limit if args.dev_limit > 0 else len(free.HEAD_IMAGES)
    if len(selected_records) != expected_n:
        raise RuntimeError(f'开发验证图数量不符：期望 {expected_n}，实际 {len(selected_records)}')

    # 预提取全部图像的实验句柄与预测 8×8 控制图（供 cross_image 对照与逐图一致性校验）
    items = []
    for record in selected_records:
        exp = free.ImageExperiment(sub_args, model, device, metrics, lut, record)
        h_feat, z_feat = s32b.verify_hz_extraction(model, lut, exp.ref, exp.source)
        preds = {}
        for mname, net in nets.items():
            s32b.verify_grid_consistency(net, h_feat, z_feat, 'hz')
            preds[mname] = s32b.head_grid8(net, h_feat, z_feat, 'hz').detach()
        items.append({'record': record, 'exp': exp, 'h': h_feat, 'z': z_feat, 'preds': preds})

    n_imgs = len(items)
    has_cross = (n_imgs >= 2)
    roll_shifts = ((2, 3), (5, 2))
    rows = []
    map_stat_buckets = {}

    def record_mstats(key, g):
        map_stat_buckets.setdefault(key, []).append(map_stats(g))

    for i, it in enumerate(items):
        exp = it['exp']
        stem = Path(exp.name).stem
        nat = {**exp.native_row, **s32.stream_rd(args, exp.native_row)}
        u2, _ = measure_compact_with_trace(args, exp, 'uniform_2', 'uniform', None, 2)
        row = {'image': exp.name, 'native': nat, 'uniform_2': u2}

        for mname, net in nets.items():
            u_grid = it['preds'][mname]
            record_mstats(f'{mname}_pred', u_grid)

            # 1) 真实可部署 hz 模式，并在首图断言与 oracle 注入完全比特级一致
            r_pred, tr_pred = measure_compact_with_trace(args, exp, f'{mname}_pred_hz_2', 'hz', net, 2)
            if i == 0:
                r_ora, tr_ora = measure_compact_with_trace(
                    args, exp, f'{mname}_pred_ora_chk_2', 'oracle', s32.expand8(u_grid), 2)
                assert_oracle_hz_equivalence(r_ora, tr_ora, r_pred, tr_pred, f'33A:{mname}')

            # 2) 反向 -u_grid
            g_neg = -u_grid
            record_mstats(f'{mname}_neg', g_neg)
            r_neg, _ = measure_compact_with_trace(args, exp, f'{mname}_neg_2', 'oracle', s32.expand8(g_neg), 2)

            # 3) 水平 / 垂直翻转（严格保留局部平滑度与数值分布）
            g_fh = flip_grid8(u_grid, dim=-1)
            g_fv = flip_grid8(u_grid, dim=-2)
            record_mstats(f'{mname}_flip_h', g_fh)
            record_mstats(f'{mname}_flip_v', g_fv)
            r_fh, _ = measure_compact_with_trace(args, exp, f'{mname}_fliph_2', 'oracle', s32.expand8(g_fh), 2)
            r_fv, _ = measure_compact_with_trace(args, exp, f'{mname}_flipv_2', 'oracle', s32.expand8(g_fv), 2)

            # 4) 循环平移 roll（均值）
            roll_runs = []
            for r_idx, (dy, dx) in enumerate(roll_shifts):
                g_rl = roll_grid8(u_grid, dy, dx)
                record_mstats(f'{mname}_roll', g_rl)
                rr, _ = measure_compact_with_trace(args, exp, f'{mname}_roll{r_idx}_2', 'oracle', s32.expand8(g_rl), 2)
                roll_runs.append(rr)

            # 5) 原始打乱 shuffle_raw 与 32×32 标准差匹配打乱 shuffle_std
            shuf_raw_runs, shuf_std_runs = [], []
            for s_idx in range(args.shuffle_seeds):
                sd = 33100 + int(stem) * 20 + s_idx
                g_sr = shuffle_grid8(u_grid, seed=sd)
                g_ss = shuffle_grid8_std_matched(u_grid, seed=sd)
                record_mstats(f'{mname}_shuf_raw', g_sr)
                record_mstats(f'{mname}_shuf_std', g_ss)
                r_sr, _ = measure_compact_with_trace(args, exp, f'{mname}_shufraw{s_idx}_2', 'oracle', s32.expand8(g_sr), 2)
                r_ss, _ = measure_compact_with_trace(args, exp, f'{mname}_shufstd{s_idx}_2', 'oracle', s32.expand8(g_ss), 2)
                shuf_raw_runs.append(r_sr)
                shuf_std_runs.append(r_ss)

            row[f'{mname}_pred'] = r_pred
            row[f'{mname}_neg'] = r_neg
            row[f'{mname}_flip_h'] = r_fh
            row[f'{mname}_flip_v'] = r_fv
            row[f'{mname}_roll'] = average_metric_rows(roll_runs)
            row[f'{mname}_shuf_raw'] = average_metric_rows(shuf_raw_runs)
            row[f'{mname}_shuf_std'] = average_metric_rows(shuf_std_runs)

            # 6) 跨图预测图 cross_image（直接检验图像内容自适应性）
            if has_cross:
                donor_idx = (i + 1) % n_imgs
                g_cross = items[donor_idx]['preds'][mname]
                record_mstats(f'{mname}_cross_image', g_cross)
                r_cr, _ = measure_compact_with_trace(args, exp, f'{mname}_cross_2', 'oracle', s32.expand8(g_cross), 2)
                row[f'{mname}_cross_image'] = r_cr

        rows.append(row)
        preview = {
            m: (f"pred={row[f'{m}_pred']['lpips']:.5f} shuf_std={row[f'{m}_shuf_std']['lpips']:.5f} "
                f"roll={row[f'{m}_roll']['lpips']:.5f} neg={row[f'{m}_neg']['lpips']:.5f}"
                + (f" cross={row[f'{m}_cross_image']['lpips']:.5f}" if has_cross else ''))
            for m in nets
        }
        print(f'[33A {i+1}/{n_imgs}] {exp.name}', preview, flush=True)

    control_suffixes = ['pred', 'shuf_raw', 'shuf_std', 'roll', 'flip_h', 'flip_v', 'neg']
    if has_cross:
        control_suffixes.append('cross_image')

    labels = ['native', 'uniform_2']
    for m in nets:
        labels.extend([f'{m}_{sfx}' for sfx in control_suffixes])

    means = {lbl: average_metric_rows([r[lbl] for r in rows]) for lbl in labels}
    byte_stats = {lbl: byte_error_summary(rows, lbl, args.byte_tolerance) for lbl in labels if lbl != 'native'}
    map_stats_mean = {k: average_dict_rows(v) for k, v in map_stat_buckets.items()}

    paired = {}
    for m in nets:
        refs = ['native', 'uniform_2', *(f'{m}_{sfx}' for sfx in control_suffixes if sfx != 'pred')]
        for ref in refs:
            paired[f'{m}_pred__{ref}'] = s31.paired_full(rows, f'{m}_pred', ref, args.byte_tolerance)

    summary = {
        'n_images': n_imgs,
        'shuffle_seeds': args.shuffle_seeds,
        'has_cross_image': has_cross,
        'byte_tolerance': args.byte_tolerance,
        'means': means,
        'byte_error_summary': byte_stats,
        'map_stats_mean': map_stats_mean,
        'paired': paired,
        'images': [r['image'] for r in rows],
        'rows': rows,
    }
    s31.save_atomic(out_dir / 'summary.json', summary)
    print('[33A SUMMARY]', json.dumps(means), flush=True)
    return summary


# ------------------------- Part B：教师生成、Free-grid 64 与过拟合诊断 -------------------------

@torch.no_grad()
def line_search_fd_step(args, exp, base_grid, g_fd64, std_candidates, prefix):
    """沿 -g_fd64 对预定义步长候选做真实 2B 率失真搜索（含 std=0 保留起点）。"""
    candidates = [0.0, *[float(s) for s in std_candidates if float(s) > 0.0]]
    table = []
    best = None
    best_grid = None
    best_trace = None
    for s in candidates:
        if s == 0.0:
            cand_grid = base_grid.detach().float().clone()
        else:
            step = normalize_grid8_to_up_std(-g_fd64, s)
            cand_grid = free.centered((base_grid.detach().float() + step).clamp(-0.5, 0.5))
        lbl = f'{prefix}_ls_{s:.4f}'.replace('.', 'p')
        row, tr = measure_compact_with_trace(args, exp, lbl, 'oracle', s32.expand8(cand_grid), 2)
        entry = {
            'step_std': float(s),
            'rd_stream_y': row['rd_stream_y'],
            'lpips': row['lpips'],
            'dists': row['dists'],
            'actual_bytes': row['actual_bytes'],
            'byte_error': row['byte_error'],
        }
        table.append(entry)
        if best is None or row['rd_stream_y'] < best['rd_stream_y']:
            best = row
            best_grid = cand_grid
            best_trace = tr
            best_std = float(s)
    return best_grid, best_std, best, best_trace, table


@torch.no_grad()
def run_free_grid_64(args, model, metrics, lut, exp, init_grid, init_fd_grad, steps, eps):
    """无预测头 Free-grid 64 多步迭代优化对照（直接优化 8×8 网格 64 个参数，排除网络表达力混淆）。"""
    u_curr = init_grid.detach().float().clone()
    cur_hard = s32.eval_real_hard_objective(args, model, metrics, lut, exp.ref, exp.source, u_curr)
    history = [{'step': 0, 'hard_total': cur_hard['total'], 'hard_lpips': cur_hard['lpips'],
                'hard_dists': cur_hard['dists'], 'hard_rate': cur_hard['rate'],
                'u_std_32': float(s32.expand8(u_curr).std(unbiased=False))}]
    step_cands = (0.005, 0.01, 0.02, 0.03)

    for st in range(1, steps + 1):
        g = init_fd_grad if (st == 1 and init_fd_grad is not None) else s32b.compute_fd64_at(
            args, model, metrics, lut, exp.ref, exp.source, u_curr, eps=eps)
        best_u, best_val, best_s = u_curr, cur_hard, 0.0
        for s in step_cands:
            cand = free.centered((u_curr + normalize_grid8_to_up_std(-g, s)).clamp(-0.5, 0.5))
            val = s32.eval_real_hard_objective(args, model, metrics, lut, exp.ref, exp.source, cand)
            if val['total'] < best_val['total']:
                best_u, best_val, best_s = cand, val, s
        u_curr, cur_hard = best_u, best_val
        history.append({
            'step': st, 'accepted_step_std': float(best_s),
            'hard_total': cur_hard['total'], 'hard_lpips': cur_hard['lpips'],
            'hard_dists': cur_hard['dists'], 'hard_rate': cur_hard['rate'],
            'u_std_32': float(s32.expand8(u_curr).std(unbiased=False)),
        })
        if best_s == 0.0:
            break

    row_2b, tr_2b = measure_compact_with_trace(args, exp, 'free_grid64_2', 'oracle', s32.expand8(u_curr), 2)
    return u_curr, row_2b, tr_2b, history


def train_supervised_fit(width, semantic_channels, samples, device, steps=400, lr=3e-3, seed=33200):
    """直接用 MSE(u_pred, u_teacher) 监督拟合小样本教师图（同构 FreeHeadV2，记录训练曲线）。"""
    torch.manual_seed(seed)
    net = ScalableGainHead(semantic_channels, width=width, grid=8, alpha=8.0).to(device).train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * 0.05)

    curve = []
    log_pts = sorted({1, steps // 4, steps // 2, (3 * steps) // 4, steps})
    for st in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for item in samples:
            u_pred = net.forward_grid8(item['h'], item['z'], 'hz')
            loss_sum = loss_sum + F.mse_loss(u_pred, item['u_teacher'])
        loss_mean = loss_sum / len(samples)
        loss_mean.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if st in log_pts:
            with torch.no_grad():
                fm = [r2_and_cos(net.forward_grid8(it['h'], it['z'], 'hz'), it['u_teacher']) for it in samples]
            curve.append({
                'step': st, 'mse_loss': float(loss_mean.detach()),
                'r2_8x8': float(statistics.mean(m['r2_8x8'] for m in fm)),
                'cos_8x8': float(statistics.mean(m['cos_8x8'] for m in fm)),
            })

    net.eval()
    with torch.no_grad():
        fit_metrics = [r2_and_cos(net.forward_grid8(it['h'], it['z'], 'hz'), it['u_teacher']) for it in samples]
    agg = average_dict_rows(fit_metrics)
    agg['parameters'] = int(sum(p.numel() for p in net.parameters()))
    agg['width'] = int(width)
    agg['train_curve'] = curve
    return net, agg


@torch.no_grad()
def eval_student_unified(args, samples, label, net, verify_hz_on_first=True):
    """统一用 oracle 注入接口公平评价所有宽度学生，同时输出符号跨界一致率与真实 hz 一致性校验。"""
    rows = []
    flip_rows = []
    for idx, it in enumerate(samples):
        exp = it['exp']
        u_grid = net.forward_grid8(it['h'], it['z'], 'hz').detach()
        u32 = s32.expand8(u_grid)
        res, tr = measure_compact_with_trace(args, exp, f'{label}_ora', 'oracle', u32, 2)
        if verify_hz_on_first and idx == 0:
            s32b.verify_grid_consistency(net, it['h'], it['z'], 'hz')
            res_hz, tr_hz = measure_compact_with_trace(args, exp, f'{label}_hz_chk', 'hz', net, 2)
            assert_oracle_hz_equivalence(res, tr, res_hz, tr_hz, label)
        rows.append({'image': exp.name, 'native': it['native'], label: res})
        flips = symbol_flip_diagnostics(exp.native_trace['symbols'], it['teacher_trace']['symbols'], tr['symbols'])
        flips['rd_gap_vs_teacher'] = float(res['rd_stream_y'] - it['teacher_ls_2']['rd_stream_y'])
        flip_rows.append(flips)

    return {
        'train_stream_2B': average_metric_rows([r[label] for r in rows]),
        'byte_error_summary': byte_error_summary(rows, label, args.byte_tolerance),
        'symbol_flips': average_dict_rows(flip_rows),
        'hz_roundtrip_verified': bool(verify_hz_on_first),
    }


def train_online_fd_overfit(args, prepared, samples, init_state, *,
                            mode='subcoord', updates=40, k_dirs=16, lr=5e-4, seed=33400):
    """在线 FD 过拟合诊断（支持 cold/warm 起点、subcoord_K16 或 full_fd64 及中间真实 2B 评估）。"""
    _, model, device, metrics, lut, _ = prepared
    semantic_channels = model.codec_model.hyper_dec.feat_in[0].out_channels
    torch.manual_seed(seed)
    net = ScalableGainHead(semantic_channels, width=32, grid=8, alpha=8.0).to(device)
    if init_state is not None:
        net.load_state_dict(init_state, strict=True)
    net.train()

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, updates), eta_min=lr * 0.1)
    ckpt_steps = sorted({0, updates // 2, updates})
    stage_evals = {}
    curve = []

    def eval_stage(upd_idx):
        net.eval()
        ev = eval_student_unified(args, samples, f'on_{mode}_u{upd_idx}', net, verify_hz_on_first=(upd_idx == updates))
        with torch.no_grad():
            fm = average_dict_rows([r2_and_cos(net.forward_grid8(it['h'], it['z'], 'hz'), it['u_teacher']) for it in samples])
        stage_evals[f'upd{upd_idx:03d}'] = {'fit_vs_teacher': fm, **ev}
        net.train()

    eval_stage(0)
    total_forwards = 0
    for upd in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        g_norms = []
        for j, it in enumerate(samples):
            u_grid = net.forward_grid8(it['h'], it['z'], 'hz')
            if mode == 'subcoord':
                g_fd, _ = s32b.estimate_fd_subcoord(
                    args, model, metrics, lut, it['ref'], it['source'], u_grid.detach(),
                    k_dirs=k_dirs, eps=args.fd_eps, seed=seed + upd * 100 + j)
                total_forwards += 2 * k_dirs
            elif mode == 'fd64':
                g_fd = s32b.compute_fd64_at(
                    args, model, metrics, lut, it['ref'], it['source'], u_grid.detach(), eps=args.fd_eps)
                total_forwards += 128
            else:
                raise ValueError(mode)
            g_norms.append(s32.grad_norm(g_fd))
            ((u_grid * g_fd.detach()).sum() / len(samples)).backward()
        p_gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
        optimizer.step()
        scheduler.step()
        curve.append({'update': upd, 'mean_g_fd_norm': float(statistics.mean(g_norms)), 'param_grad_norm': p_gn})
        if upd in ckpt_steps:
            eval_stage(upd)

    net.eval()
    return net, {
        'mode': mode,
        'updates': int(updates),
        'k_dirs': 64 if mode == 'fd64' else int(k_dirs),
        'total_fd_forwards': int(total_forwards),
        'warm_started': init_state is not None,
        'stage_evals': stage_evals,
        'train_curve': curve,
    }


def _load_or_build_teacher_sample(args, prepared, idx, item, teacher_dir, init_net, seen, manifest_sha):
    """生成或从缓存加载单张训练图的完整教师数据（因果先验 + 64×2 动作收益 + 真实 2B 步长搜索）。"""
    splits, model, device, metrics, lut, _ = prepared
    del splits
    rec, x0, y0 = item
    stem = Path(rec['name']).stem
    crop_seed = args.seed + 33000 + idx + 1
    torch.manual_seed(crop_seed)
    ref = fit.train_tensor(item, 512, device, seen)
    source = free.source_for(model, ref, crop_seed)

    exp_dir = teacher_dir.parent / f'train_{idx:02d}_{stem}'
    exp = CropExperiment(args, model, metrics, lut, ref, source, exp_dir, f'train_{idx:02d}_{rec["name"]}')

    cache_file = (args.load_teacher_cache / f'{idx:02d}_{stem}.pt') if args.load_teacher_cache else (teacher_dir / f'{idx:02d}_{stem}.pt')
    loaded_cache = None
    if cache_file.is_file() and (args.load_teacher_cache is not None or args.resume):
        cand = torch.load(cache_file, map_location='cpu', weights_only=False)
        meta = cand.get('meta', {})
        if (meta.get('name') == rec['name']
                and meta.get('x') == x0 and meta.get('y') == y0
                and meta.get('teacher_start') == args.teacher_start
                and abs(float(meta.get('fd_eps', -1)) - args.fd_eps) < 1e-9
                and meta.get('checkpoint_lambda') == args.checkpoint_lambda):
            loaded_cache = cand

    if loaded_cache is not None:
        cf = loaded_cache['causal_features']
        h_feat = cf['h'].to(device)
        z_feat = cf['z'].to(device)
        base_grid = loaded_cache['base_grid'].to(device)
        g_fd64 = loaded_cache['g_fd64'].to(device)
        u_teacher_fixed = loaded_cache['u_teacher_fixed'].to(device)
        u_teacher_ls = loaded_cache['u_teacher_ls'].to(device)
        best_ls_std = float(loaded_cache['best_ls_std'])
        ls_table = loaded_cache['line_search_table']
        prior_meta = loaded_cache['meta'].get('prior_meta', {})
        action_trace = loaded_cache.get('action_trace')
        from_cache = True
    else:
        if args.capture_actions:
            priors = s32b.extract_stage33_priors(model, lut, ref, source, verify_causal=True)
            h_feat, z_feat = priors['h'], priors['z']
            prior_meta = priors['prior_meta']
        else:
            priors = None
            h_feat, z_feat = s32b.verify_hz_extraction(model, lut, ref, source)
            prior_meta = {'causal_verified': False}

        if args.teacher_start == 'warm':
            s32b.verify_grid_consistency(init_net, h_feat, z_feat, 'hz')
            base_grid = init_net.forward_grid8(h_feat, z_feat, 'hz').detach().float()
        else:
            base_grid = torch.zeros((1, 1, 8, 8), device=device, dtype=torch.float32)

        if args.capture_actions:
            fd_out = s32b.compute_fd64_with_actions(args, model, metrics, lut, ref, source, base_grid, eps=args.fd_eps)
            g_fd64 = fd_out['gradient']
            action_trace = fd_out['trace']
        else:
            g_fd64 = s32b.compute_fd64_at(args, model, metrics, lut, ref, source, base_grid, eps=args.fd_eps)
            action_trace = None

        u_teacher_fixed = free.centered(
            (base_grid + normalize_grid8_to_up_std(-g_fd64, args.teacher_std)).clamp(-0.5, 0.5))
        std_cands = [float(x) for x in args.teacher_std_candidates.split(',') if x.strip()]
        u_teacher_ls, best_ls_std, _r_ls, _tr_ls, ls_table = line_search_fd_step(
            args, exp, base_grid, g_fd64, std_cands, prefix='teacher')
        from_cache = False

    # 统一在当前运行中执行真实 2B 评估并获取精确 trace（含符号）
    r_u2, _ = measure_compact_with_trace(args, exp, 'uniform_2', 'uniform', None, 2)
    r_base, _ = measure_compact_with_trace(args, exp, 'base_start_2', 'oracle', s32.expand8(base_grid), 2)
    r_fixed, _ = measure_compact_with_trace(args, exp, 'teacher_fd64_fixed_2', 'oracle', s32.expand8(u_teacher_fixed), 2)
    r_ls, tr_ls = measure_compact_with_trace(args, exp, 'teacher_fd64_ls_2', 'oracle', s32.expand8(u_teacher_ls), 2)

    # 落盘可复用教师样本缓存
    out_cache = teacher_dir / f'{idx:02d}_{stem}.pt'
    if not from_cache or not out_cache.is_file():
        payload = {
            'meta': {
                'idx': idx,
                'name': rec['name'],
                'x': x0, 'y': y0, 'crop_size': 512,
                'seed': args.seed, 'crop_seed': crop_seed,
                'checkpoint_lambda': args.checkpoint_lambda,
                'lpips_weight': args.lpips_weight,
                'dists_weight': args.dists_weight,
                'rate_weight': args.rate_weight,
                'fd_eps': args.fd_eps,
                'teacher_start': args.teacher_start,
                'init_ckpt': str(args.ckpt_antithetic) if args.teacher_start == 'warm' else None,
                'manifest_sha256': manifest_sha,
                'prior_meta': prior_meta,
            },
            'causal_features': {
                'h': h_feat.detach().cpu(),
                'z': z_feat.detach().cpu(),
                **({
                    'mu0': priors['mu0'].detach().cpu(),
                    'sigma0': priors['sigma0'].detach().cpu(),
                    'mu_causal': priors['mu_causal'].detach().cpu(),
                    'sigma_causal': priors['sigma_causal'].detach().cpu(),
                } if (not from_cache and priors is not None) else (
                    {k: loaded_cache['causal_features'][k]
                     for k in ('mu0', 'sigma0', 'mu_causal', 'sigma_causal')
                     if k in loaded_cache['causal_features']}
                )),
            },
            'privileged_diagnostic': {
                **({'residual0': priors['residual0'].detach().cpu()}
                   if (not from_cache and priors is not None)
                   else loaded_cache.get('privileged_diagnostic', {})),
            },
            'base_grid': base_grid.detach().cpu(),
            'g_fd64': g_fd64.detach().cpu(),
            'action_trace': action_trace,
            'u_teacher_fixed': u_teacher_fixed.detach().cpu(),
            'u_teacher_ls': u_teacher_ls.detach().cpu(),
            'best_ls_std': float(best_ls_std),
            'line_search_table': ls_table,
            'stream_evals': {
                'native': exp.native_row,
                'uniform_2': r_u2,
                'base_start_2': r_base,
                'teacher_fd64_fixed_2': r_fixed,
                'teacher_fd64_ls_2': r_ls,
            },
        }
        torch.save(payload, out_cache)

    return {
        'idx': idx, 'name': exp.name, 'ref': ref, 'source': source, 'exp': exp,
        'h': h_feat, 'z': z_feat, 'base_grid': base_grid, 'g_fd64': g_fd64,
        'u_teacher_fixed': u_teacher_fixed, 'u_teacher': u_teacher_ls,
        'best_ls_std': best_ls_std, 'line_search_table': ls_table,
        'prior_meta': prior_meta, 'from_cache': from_cache,
        'native': exp.native_row, 'uniform_2': r_u2, 'base_start_2': r_base,
        'teacher_fixed_2': r_fixed, 'teacher_ls_2': r_ls, 'teacher_trace': tr_ls,
    }


def run_part_b_overfit(args, prepared):
    """Part B：FD64 教师质量验证与动作缓存 + Free-grid 64 + 1/4/16 图容量与在线优化器诊断。"""
    from safetensors.torch import load_file, save_file

    splits, model, device, metrics, lut, _ = prepared
    out_dir = args.output / 'part_b_overfit'
    teacher_dir = out_dir / 'teachers'
    teacher_dir.mkdir(parents=True, exist_ok=True)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    semantic_channels = model.codec_model.hyper_dec.feat_in[0].out_channels
    init_net = None
    init_state = None
    if args.ckpt_antithetic and args.ckpt_antithetic.is_file():
        init_state = load_file(args.ckpt_antithetic)
        init_net = ScalableGainHead(semantic_channels, width=32, grid=8, alpha=8.0).to(device)
        init_net.load_state_dict(init_state, strict=True)
        init_net.eval()

    plan = fit.choose_crops(splits['train'], 512, args.n_train_max, args.seed + 33000)
    s31.save_atomic(out_dir / 'train_subset_plan.json', [[r['name'], x, y] for r, x, y in plan])
    manifest_sha = base.sha256(args.manifest)

    samples = []
    seen = set()
    t0 = time.perf_counter()

    for idx, item in enumerate(plan):
        sample = _load_or_build_teacher_sample(sub_args, prepared, idx, item, teacher_dir, init_net, seen, manifest_sha)
        samples.append(sample)
        print(f'[33B-Teacher {idx+1}/{args.n_train_max} {"CACHE" if sample["from_cache"] else "FRESH"}] '
              f'{sample["name"]} ({time.perf_counter()-t0:.1f}s) best_std={sample["best_ls_std"]:.4f} | '
              f'RD nat={sample["native"]["rd_stream_y"]:.5f} base={sample["base_start_2"]["rd_stream_y"]:.5f} '
              f'fix={sample["teacher_fixed_2"]["rd_stream_y"]:.5f} ls={sample["teacher_ls_2"]["rd_stream_y"]:.5f} | '
              f'LPIPS base={sample["base_start_2"]["lpips"]:.5f}->ls={sample["teacher_ls_2"]["lpips"]:.5f} '
              f'DISTS base={sample["base_start_2"]["dists"]:.5f}->ls={sample["teacher_ls_2"]["dists"]:.5f}',
              flush=True)

    # N=1 多步无网络 Free-grid 64 对照（仅当 free_grid_steps > 1 且非 teacher_only，或显式开启时运行）
    free_grid_report = None
    if args.free_grid_steps > 1:
        s0 = samples[0]
        fg_grid, fg_row, fg_tr, fg_hist = run_free_grid_64(
            sub_args, model, metrics, lut, s0['exp'], s0['base_grid'], s0['g_fd64'],
            steps=args.free_grid_steps, eps=args.fd_eps)
        torch.save({'free_grid': fg_grid.cpu(), 'history': fg_hist, 'stream_2B': fg_row}, out_dir / 'free_grid64_n1.pt')
        free_grid_report = {
            'image': s0['name'],
            'steps': args.free_grid_steps,
            'base_start_2B': s0['base_start_2'],
            'teacher_fd64_ls_2B': s0['teacher_ls_2'],
            'free_grid64_2B': fg_row,
            'map_stats': map_stats(fg_grid),
            'symbol_flips_vs_teacher_ls': symbol_flip_diagnostics(
                s0['exp'].native_trace['symbols'], s0['teacher_trace']['symbols'], fg_tr['symbols']),
            'history': fg_hist,
        }
        print(f'[33B-FreeGrid64 n=1] base_RD={s0["base_start_2"]["rd_stream_y"]:.5f} '
              f'ls1_RD={s0["teacher_ls_2"]["rd_stream_y"]:.5f} fg_RD={fg_row["rd_stream_y"]:.5f} '
              f'LPIPS={fg_row["lpips"]:.5f} DISTS={fg_row["dists"]:.5f}', flush=True)

    teacher_manifest = {
        'n_samples': len(samples),
        'teacher_start': args.teacher_start,
        'fd_eps': args.fd_eps,
        'capture_actions': bool(args.capture_actions),
        'checkpoint_lambda': args.checkpoint_lambda,
        'weights': {'lpips': args.lpips_weight, 'dists': args.dists_weight, 'rate': args.rate_weight},
        'means': {
            'native': average_metric_rows([s['native'] for s in samples]),
            'uniform_2': average_metric_rows([s['uniform_2'] for s in samples]),
            'base_start_2': average_metric_rows([s['base_start_2'] for s in samples]),
            'teacher_fd64_fixed_2': average_metric_rows([s['teacher_fixed_2'] for s in samples]),
            'teacher_fd64_ls_2': average_metric_rows([s['teacher_ls_2'] for s in samples]),
        },
        'teacher_ls_improved_over_base_count': sum(
            s['teacher_ls_2']['rd_stream_y'] < s['base_start_2']['rd_stream_y'] for s in samples
        ),
        'mean_best_ls_std': float(statistics.mean(s['best_ls_std'] for s in samples)),
        'prior_meta_sample0': samples[0]['prior_meta'],
        'free_grid64_n1': free_grid_report,
        'files': [f'{s["idx"]:02d}_{Path(plan[s["idx"]][0]["name"]).stem}.pt' for s in samples],
    }
    s31.save_atomic(teacher_dir / 'manifest.json', teacher_manifest)

    if args.teacher_only:
        summary = {'teacher_only': True, 'teacher_manifest': teacher_manifest}
        s31.save_atomic(out_dir / 'summary.json', summary)
        print('[33B] --teacher-only 完成，已保存教师缓存与验收报告', flush=True)
        return summary

    widths = [int(w) for w in args.widths.split(',') if w.strip()]
    subset_sizes = [n for n in (1, 4, 16) if n <= len(samples)]
    if len(samples) not in subset_sizes:
        subset_sizes.append(len(samples))
    subset_sizes = sorted(set(subset_sizes))

    overfit_report = {}
    dev_val_evals = {}
    online_init = init_state if (args.online_start == 'warm' or (args.online_start == 'auto' and args.teacher_start == 'warm')) else None

    for n in subset_sizes:
        sub = samples[:n]
        entry = {
            'n': n,
            'native_mean': average_metric_rows([it['native'] for it in sub]),
            'uniform_2_mean': average_metric_rows([it['uniform_2'] for it in sub]),
            'base_start_2_mean': average_metric_rows([it['base_start_2'] for it in sub]),
            'teacher_fd64_fixed_2_mean': average_metric_rows([it['teacher_fixed_2'] for it in sub]),
            'teacher_fd64_ls_2_mean': average_metric_rows([it['teacher_ls_2'] for it in sub]),
        }

        # B1: 同构多宽度容量消融（w32 / w64 / w128），统一 oracle 评价 + hz 回环校验 + 保存权重
        for w in widths:
            tag = f'w{w}'
            net, fit_stats = train_supervised_fit(w, semantic_channels, sub, device, steps=args.sup_steps, lr=3e-3, seed=33200 + n * 10 + w)
            save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
                      out_dir / f'student_sup_{tag}_n{n}.safetensors')
            ev = eval_student_unified(sub_args, sub, f'sup_{tag}_n{n}_2', net, verify_hz_on_first=True)
            entry[f'sup_{tag}'] = {'fit': fit_stats, **ev}
            print(f'[33B-Sup n={n:2d} {tag:4s} ({fit_stats["parameters"]:6d}p)] '
                  f'R2={fit_stats["r2_8x8"]:+.3f} flipF1={ev["symbol_flips"]["flip_f1"]:.3f} | '
                  f'RD teach={entry["teacher_fd64_ls_2_mean"]["rd_stream_y"]:.5f} stu={ev["train_stream_2B"]["rd_stream_y"]:.5f} | '
                  f'LPIPS stu={ev["train_stream_2B"]["lpips"]:.5f} DISTS stu={ev["train_stream_2B"]["dists"]:.5f}',
                  flush=True)

            if n == subset_sizes[-1] and not args.skip_dev_eval:
                ev_dev = s31.eval_heads_compact(args, prepared, out_dir / f'dev_val_sup_{tag}_n{n}', {'hz': net})
                dev_val_evals[f'sup_{tag}'] = {k: v for k, v in ev_dev.items() if k != 'rows'}

        # B2: 在线 FD 优化器诊断（N=1 对比 K16 与同算力预算 Full-FD64；N=4 跑 K16）
        if n in (1, 4) and not args.skip_online_overfit and args.online_updates > 0:
            net_k16, rep_k16 = train_online_fd_overfit(
                sub_args, prepared, sub, online_init,
                mode='subcoord', updates=args.online_updates, k_dirs=16, lr=5e-4, seed=33400 + n)
            save_file({k: v.detach().cpu().contiguous() for k, v in net_k16.state_dict().items()},
                      out_dir / f'student_online_k16_n{n}.safetensors')
            entry['online_subcoord16'] = rep_k16
            last_k = f'upd{args.online_updates:03d}'
            print(f'[33B-Online-K16 n={n:2d}] fwds={rep_k16["total_fd_forwards"]} '
                  f'RD={rep_k16["stage_evals"][last_k]["train_stream_2B"]["rd_stream_y"]:.5f} '
                  f'LPIPS={rep_k16["stage_evals"][last_k]["train_stream_2B"]["lpips"]:.5f} '
                  f'DISTS={rep_k16["stage_evals"][last_k]["train_stream_2B"]["dists"]:.5f}', flush=True)

            if n == 1:
                fd64_upds = max(1, (args.online_updates * 16) // 64)
                net_fd, rep_fd = train_online_fd_overfit(
                    sub_args, prepared, sub, online_init,
                    mode='fd64', updates=fd64_upds, k_dirs=64, lr=5e-4, seed=33400 + n)
                save_file({k: v.detach().cpu().contiguous() for k, v in net_fd.state_dict().items()},
                          out_dir / f'student_online_fd64_n{n}.safetensors')
                entry['online_fd64_budget_matched'] = rep_fd
                last_f = f'upd{fd64_upds:03d}'
                print(f'[33B-Online-FD64 n=1] upds={fd64_upds} fwds={rep_fd["total_fd_forwards"]} '
                      f'RD={rep_fd["stage_evals"][last_f]["train_stream_2B"]["rd_stream_y"]:.5f} '
                      f'LPIPS={rep_fd["stage_evals"][last_f]["train_stream_2B"]["lpips"]:.5f} '
                      f'DISTS={rep_fd["stage_evals"][last_f]["train_stream_2B"]["dists"]:.5f}', flush=True)

        overfit_report[f'n{n}'] = entry

    summary = {
        'teacher_only': False,
        'teacher_manifest': teacher_manifest,
        'overfit': overfit_report,
        'dev_val_evals_nmax': dev_val_evals,
    }
    s31.save_atomic(out_dir / 'summary.json', summary)
    return summary


def validate_args(parser, args):
    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if args.shuffle_seeds < 1:
        parser.error('--shuffle-seeds 必须 >= 1')
    if args.n_train_max < 1:
        parser.error('--n-train-max 必须 >= 1')
    if args.dev_limit < 0:
        parser.error('--dev-limit 必须 >= 0')
    if args.fd_eps <= 0:
        parser.error('--fd-eps 必须 > 0')
    if args.teacher_std <= 0:
        parser.error('--teacher-std 必须 > 0')
    if args.sup_steps < 1:
        parser.error('--sup-steps 必须 >= 1')
    if args.online_updates < 0:
        parser.error('--online-updates 必须 >= 0')
    if args.free_grid_steps < 0:
        parser.error('--free-grid-steps 必须 >= 0')
    if args.byte_tolerance < 0:
        parser.error('--byte-tolerance 必须 >= 0')
    if args.part in ('all', 'b') and args.teacher_start == 'warm':
        if not (args.ckpt_antithetic and args.ckpt_antithetic.is_file()):
            parser.error('--teacher-start warm 必须提供有效的 --ckpt-antithetic 文件')
    if args.part in ('all', 'b') and args.capture_actions:
        if not (hasattr(s32b, 'compute_fd64_with_actions') and hasattr(s32b, 'extract_stage33_priors')):
            parser.error('--capture-actions 需要 32b_onedc_fd_pilot 提供 compute_fd64_with_actions 与 extract_stage33_priors')
    if args.output.exists() and not args.resume:
        parser.error('输出目录已存在（如需断点续跑请加 --resume）')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--part', choices=('all', 'a', 'b'), default='all')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--ckpt-antithetic', type=Path)
    parser.add_argument('--ckpt-subcoord32', type=Path)
    parser.add_argument('--ckpt-subcoord', type=Path)
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=1.8)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--lpips-weight', type=float, default=1.0)
    parser.add_argument('--dists-weight', type=float, default=1.0)
    parser.add_argument('--rate-weight', type=float)
    parser.add_argument('--dev-limit', type=int, default=0, help='Part A 开发验证图数量上限，0 表示全部 20 张')
    parser.add_argument('--shuffle-seeds', type=int, default=5)
    parser.add_argument('--n-train-max', type=int, default=16)
    parser.add_argument('--teacher-start', choices=('zero', 'warm'), default='warm')
    parser.add_argument('--fd-eps', type=float, default=0.03)
    parser.add_argument('--teacher-std', type=float, default=0.025)
    parser.add_argument('--teacher-std-candidates', type=str, default='0.005,0.01,0.02,0.025,0.04,0.06')
    parser.add_argument('--capture-actions', action='store_true')
    parser.add_argument('--teacher-only', action='store_true')
    parser.add_argument('--load-teacher-cache', type=Path)
    parser.add_argument('--free-grid-steps', type=int, default=4, help='N=1 无网络 Free-grid 64 迭代步数，<=1 跳过')
    parser.add_argument('--widths', type=str, default='32,64,128')
    parser.add_argument('--sup-steps', type=int, default=400)
    parser.add_argument('--online-start', choices=('auto', 'cold', 'warm'), default='auto')
    parser.add_argument('--online-updates', type=int, default=32)
    parser.add_argument('--skip-online-overfit', action='store_true')
    parser.add_argument('--skip-dev-eval', action='store_true')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)

    prepared = free.prepare(args)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    s31.save_atomic(args.output / 'config.json', {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'manifest_sha256': base.sha256(args.manifest),
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
    })

    sa = run_part_a_shuffle(args, prepared) if args.part in ('all', 'a') else None
    sb = run_part_b_overfit(args, prepared) if args.part in ('all', 'b') else None
    s31.save_atomic(args.output / 'summary.json', {
        'part': args.part,
        'part_a_output_shuffle': None if sa is None else {k: v for k, v in sa.items() if k != 'rows'},
        'part_b_overfit': sb,
    })
    print('STAGE 33 COMPLETE', flush=True)


if __name__ == '__main__':
    main()
