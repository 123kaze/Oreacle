#!/usr/bin/env python3
"""第 35E 阶段：码率约束下的真实量化动作价值诊断（E0 -> E1 -> E2 -> E3 递进消融 + 同子集 Oracle 联合对照）。

核心科学问题：
  在 35D 中，连续幅度策略 D1 在 0B 下显著优于 D0（15/20, CI 不跨零），但在 2B 等字节协议下增益缩小。
  现有动作价值标签（E0）测自固定 s=0 + 估计码率 + 浮点 RGB；真实 2B 部署会执行全局尺度重匹配 s*(u)。
  究竟是代理误差（E0->E1）、工作点变化（E1->E2），还是动作后的全局码率重匹配（E2->E3）主导了价值偏移？
  以及：用 E3 真实等码率动作价值指导的联合动作，是否真的在真实 2B 完整码流 RD 上优于 E0 与 upd0？

四组递进动作价值口径（相同原图、相同 base_grid、相同随机采样坐标、相同 ±ε=±0.03 扰动）：
- E0：已有缓存标签（fixed_s0 + estimated_bpp_hard_y + float RGB01）
- E1：固定 s=0（0B 协议），真实算术编码码流 + RGB8 失真
- E2：固定基础地图最优 2B 尺度 s*(u_base)，动作后不重搜尺度，真实码流 + RGB8 失真
- E3：每个动作执行后重新搜索 2B 最优全局尺度 s*(u_pert)，真实完整码流 RD 价值

预锁定主要对照（运行前确定，杜绝事后挑选）：
- 主对照：Top-8、η=0.5、真实 2B 协议下的 `ora_E3_topk8_eta050_2` vs `ora_E0_topk8_eta050_2`（及 vs `upd0_2`、`rand_match_E3`）；
- 其余 `(Top-4, 0.5) / (Top-16, 0.5) / (Top-8, 1.0)` 及 `0B` 结果作为辅助敏感性分析。

工程与严谨约束：
- 零新网络、零重训、零大批量新教师、绝不触碰 20 张开发验证图与 Kodak/CLIC。
- 按 (exp, scale) 缓存 uniform 编码轨迹，首图在零动作与非零动作缓存命中路径上均验证 .bin 字节与无缓存版完全一致。
- 支持真正的逐图断点恢复（--resume 先校验配置与指纹一致，再复用已落盘的 record.json）。
- 可选加载冻结的 Stage 35C M1/M3 权重，在同 8 图 × 16 格上评估其预测值对 E0/E1/E2/E3 的训练域一致性诊断。
"""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import statistics

import numpy as np
import torch


def load_sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f'缺少依赖脚本: {filename}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s35 = load_sibling('stage35', '35_onedc_action_value.py')
s34, s33, s32b, s32, s31, free, fit, base = (
    s35.s34, s35.s33, s35.s32b, s35.s32, s35.s31, s35.free, s35.fit, s35.base,
)

SOURCES = ('E0', 'E1', 'E2', 'E3')
PAIR_COMPARISONS = (
    ('E0', 'E1'),
    ('E1', 'E2'),
    ('E2', 'E3'),
    ('E0', 'E2'),
    ('E0', 'E3'),
    ('E1', 'E3'),
)
ORACLE_POLICIES = (
    ('topk4_eta050', 4, 0.5),
    ('topk8_eta050', 8, 0.5),
    ('topk16_eta050', 16, 0.5),
    ('topk8_eta100', 8, 1.0),
)
PRIMARY_ORACLE_POLICY = 'topk8_eta050'


# ------------------------- 1. 带 uniform 缓存的精确真实码流评估 -------------------------

@torch.no_grad()
def measure_oracle_cached(args, exp, label, u32, *, overhead, uniform_cache, fixed_scale=None, keep_bin=False):
    """严格等价于 s33.measure_compact_with_trace('oracle', u32, overhead)，支持固定尺度与 uniform 缓存。"""
    def encode_fn(scale):
        oq, trace = exp.encode('oracle', u32, scale)
        return s31.pack_compact(scale, oq[free.HEADER.size:], overhead), trace

    if fixed_scale is not None:
        scale, trials = int(fixed_scale), 1
        data, trace = encode_fn(scale)
    elif overhead == 0:
        scale, trials = 0, 1
        data, trace = encode_fn(0)
    else:
        scale, (expected,), trials = s35.rate.match_bytes(lambda s: encode_fn(s)[:1], exp.target)
        data, trace = encode_fn(scale)
        if expected != data:
            raise RuntimeError(f'{label}: 重复编码结果不一致')

    path = exp.out / f'{label}.bin'
    path.write_bytes(data)
    parsed_scale, body = s31.unpack_compact(path.read_bytes(), overhead)
    if parsed_scale != scale:
        raise RuntimeError(f'{label}: 紧凑头尺度回读不一致')

    alloc = free.Allocation(exp.codec, exp.lut, 'oracle', u32, parsed_scale)
    with alloc.attach():
        rgb = exp.model.decode(stream=body)
    s35.rate.verify_trace(trace, alloc.prior.trace)
    row = exp.score(rgb, body, overhead)
    if path.stat().st_size != row['actual_bytes']:
        raise RuntimeError(f'{label}: 落盘文件长度不符')
    if not keep_bin:
        path.unlink(missing_ok=True)

    delta = trace['delta'].float()
    cache_hit = scale in uniform_cache
    if not cache_hit:
        uniform_cache[scale] = exp.encode('uniform', None, scale)[1]
    ref_trace = uniform_cache[scale]
    sym_changed = sum(int((a != b).sum()) for a, b in zip(trace['symbols'], ref_trace['symbols'], strict=True))
    sym_total = sum(a.numel() for a in trace['symbols'])
    row.update(
        scale_q8=int(scale),
        overhead=int(overhead),
        trials=int(trials),
        roundtrip_exact=True,
        uniform_cache_hit=bool(cache_hit),
        effective_std=float(delta.log2().std(unbiased=False)),
        levels=int(delta.unique().numel()),
        active=float((delta != ref_trace['delta'].float()).float().mean()),
        symbol_change=float(sym_changed / sym_total),
        byte_err=int(row['actual_bytes'] - exp.target),
    )
    row.update(s32.stream_rd(args, row))
    return row, trace


# ------------------------- 2. 统计、一致性与敏感性分析工具 -------------------------

def _safe_pearson_flag(a, b):
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.size < 2 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return None, True
    return float(np.corrcoef(x, y)[0, 1]), False


def _safe_spearman_flag(a, b):
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.size < 2:
        return None, True
    return _safe_pearson_flag(s35._average_ranks_np(x), s35._average_ranks_np(y))


def _summarize_img_corrs(vals_with_flags):
    valid = [v for v, deg in vals_with_flags if not deg and v is not None]
    n_deg = sum(1 for _, deg in vals_with_flags if deg)
    if not valid:
        return {'mean': None, 'std': None, 'min': None, 'max': None, 'n_valid': 0, 'n_degenerate': int(n_deg)}
    return {
        'mean': float(statistics.mean(valid)),
        'std': float(statistics.stdev(valid)) if len(valid) > 1 else 0.0,
        'min': float(min(valid)),
        'max': float(max(valid)),
        'n_valid': len(valid),
        'n_degenerate': int(n_deg),
    }


def _best_action_3way(vm, vp):
    """与 Stage 35 argmax_gated 一致的三元最优动作：-1 / 0 / +1。"""
    if max(vm, vp) <= 0.0 or vm == vp:
        return 0
    return 1 if vp > vm else -1


def _topk_pos_indices(cells, key_m, key_p, k):
    scored = []
    for j, cell in enumerate(cells):
        bv = max(float(cell[key_m]), float(cell[key_p]))
        if bv > 0.0:
            scored.append((bv, j))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return {j for _, j in scored[:min(int(k), len(scored))]}


def compute_pair_alignment(per_image_records, src_a, src_b):
    """以原图为统计单位报告逐图相关性均值/标准差/退化计数，同时给出池化指标、符号与方向一致率及 Top-K 重合率。"""
    va_all, vb_all = [], []
    da_all, db_all = [], []
    both_pos = a_only = b_only = both_nonpos = 0
    agree_3way = 0
    agree_2way = 0
    n_2way = 0
    n_cells = 0

    img_p, img_s, img_dp, img_ds = [], [], [], []
    img_topk_ov = {4: [], 8: []}
    img_topk_jac = {4: [], 8: []}

    for rec in per_image_records:
        cells = rec['cells']
        va_img, vb_img = [], []
        da_img, db_img = [], []
        for c in cells:
            for side in ('minus', 'plus'):
                a = float(c[f'{src_a}_{side}'])
                b = float(c[f'{src_b}_{side}'])
                va_img.append(a)
                vb_img.append(b)
                if a > 0 and b > 0:
                    both_pos += 1
                elif a > 0 and b <= 0:
                    a_only += 1
                elif a <= 0 and b > 0:
                    b_only += 1
                else:
                    both_nonpos += 1

            am, ap = float(c[f'{src_a}_minus']), float(c[f'{src_a}_plus'])
            bm, bp = float(c[f'{src_b}_minus']), float(c[f'{src_b}_plus'])
            da = ap - am
            db = bp - bm
            da_img.append(da)
            db_img.append(db)
            n_cells += 1
            if _best_action_3way(am, ap) == _best_action_3way(bm, bp):
                agree_3way += 1
            if abs(da) > 1e-12 and abs(db) > 1e-12:
                n_2way += 1
                if da * db > 0:
                    agree_2way += 1

        va_all.extend(va_img)
        vb_all.extend(vb_img)
        da_all.extend(da_img)
        db_all.extend(db_img)
        img_p.append(_safe_pearson_flag(va_img, vb_img))
        img_s.append(_safe_spearman_flag(va_img, vb_img))
        img_dp.append(_safe_pearson_flag(da_img, db_img))
        img_ds.append(_safe_spearman_flag(da_img, db_img))

        for k in (4, 8):
            sa = _topk_pos_indices(cells, f'{src_a}_minus', f'{src_a}_plus', k)
            sb = _topk_pos_indices(cells, f'{src_b}_minus', f'{src_b}_plus', k)
            inter = len(sa & sb)
            union = len(sa | sb)
            denom_k = min(k, len(cells))
            img_topk_ov[k].append(float(inter / denom_k) if denom_k > 0 else 0.0)
            img_topk_jac[k].append(float(inter / union) if union > 0 else 1.0)

    n_actions = len(va_all)
    pos_union = both_pos + a_only + b_only
    p_pool, p_pool_deg = _safe_pearson_flag(va_all, vb_all)
    s_pool, s_pool_deg = _safe_spearman_flag(va_all, vb_all)
    dp_pool, dp_pool_deg = _safe_pearson_flag(da_all, db_all)
    ds_pool, ds_pool_deg = _safe_spearman_flag(da_all, db_all)

    return {
        'n_images': len(per_image_records),
        'n_cells': n_cells,
        'n_actions': n_actions,
        'action_pearson_pooled': p_pool,
        'action_pearson_pooled_degenerate': p_pool_deg,
        'action_spearman_pooled': s_pool,
        'action_spearman_pooled_degenerate': s_pool_deg,
        'action_pearson_per_img': _summarize_img_corrs(img_p),
        'action_spearman_per_img': _summarize_img_corrs(img_s),
        'diff_pearson_pooled': dp_pool,
        'diff_pearson_pooled_degenerate': dp_pool_deg,
        'diff_spearman_pooled': ds_pool,
        'diff_spearman_pooled_degenerate': ds_pool_deg,
        'diff_pearson_per_img': _summarize_img_corrs(img_dp),
        'diff_spearman_per_img': _summarize_img_corrs(img_ds),
        'pos_neg_sign_agreement': float((both_pos + both_nonpos) / n_actions) if n_actions else 0.0,
        'pos_set_jaccard': float(both_pos / pos_union) if pos_union > 0 else 1.0,
        'pos_confusion': {
            'both_pos': both_pos, 'a_pos_b_nonpos': a_only,
            'a_nonpos_b_pos': b_only, 'both_nonpos': both_nonpos,
        },
        'best_action_3way_agreement': float(agree_3way / n_cells) if n_cells else 0.0,
        'direction_2way_agreement_nontied': float(agree_2way / n_2way) if n_2way else 0.0,
        'n_nontied_2way': n_2way,
        'topk_overlap_k4': float(statistics.mean(img_topk_ov[4])),
        'topk_jaccard_k4': float(statistics.mean(img_topk_jac[4])),
        'topk_overlap_k8': float(statistics.mean(img_topk_ov[8])),
        'topk_jaccard_k8': float(statistics.mean(img_topk_jac[8])),
    }


def _pair_vec_stats(a, b):
    p, p_deg = _safe_pearson_flag(a, b)
    s, s_deg = _safe_spearman_flag(a, b)
    agree = float(sum(1 for x, y in zip(a, b) if (x > 0) == (y > 0)) / len(a)) if a else 0.0
    return {'n': len(a), 'pearson': p, 'pearson_deg': p_deg, 'spearman': s, 'spearman_deg': s_deg, 'sign_agreement': agree}


def compute_component_diagnostics(per_image_records, args):
    """拆解 E0->E1 代理误差、E2->E3 尺度补偿与 ±2B/4B/8B 字节容差敏感性、以及探测/联合变换路径一致性。"""
    e0_dl, e1_dl, e0_dd, e1_dd, e0_dr, e1_dr = [], [], [], [], [], []
    action_tuples = []  # (e0, e2, e3_j, e3_d, base_be, act_be)
    e3_rate_res = []
    e3_abs_be, e3_abs_ds = [], []
    e3_scale_changed = 0
    e2_vs_e3_diff_when_same_s = 0.0
    n_same_s = 0

    base_clamp_fracs, pert_clamp_fracs, max_path_diffs = [], [], []
    max_abs_u_base, max_abs_g_pert = 0.0, 0.0

    for rec in per_image_records:
        s_base = int(rec['baselines']['E2_E3_2B']['scale_q8'])
        base_be = abs(int(rec['baselines']['E2_E3_2B']['byte_err']))
        tc = rec.get('transform_check', {})
        if tc:
            base_clamp_fracs.append(float(tc['base_exceeds_clamp_frac']))
            pert_clamp_fracs.append(float(tc['pert_triggers_clamp_frac']))
            max_path_diffs.append(float(tc['max_abs_u32_diff_probe_vs_compose']))
            max_abs_u_base = max(max_abs_u_base, float(tc['max_abs_u_base']))
            max_abs_g_pert = max(max_abs_g_pert, float(tc['max_abs_g_pert']))

        for c in rec['cells']:
            for side in ('minus', 'plus'):
                e0_dl.append(float(c[f'E0_{side}_d_lpips']))
                e1_dl.append(float(c[f'E1_{side}_d_lpips']))
                e0_dd.append(float(c[f'E0_{side}_d_dists']))
                e1_dd.append(float(c[f'E1_{side}_d_dists']))
                e0_dr.append(float(c[f'E0_{side}_d_rate']))
                e1_dr.append(float(c[f'E1_{side}_d_rate']))

                v0 = float(c[f'E0_{side}'])
                v2 = float(c[f'E2_{side}'])
                v3 = float(c[f'E3_{side}'])
                d_lp3 = float(c[f'E3_{side}_d_lpips'])
                d_di3 = float(c[f'E3_{side}_d_dists'])
                d_rt3 = float(c[f'E3_{side}_d_rate_total'])
                v3_dist = -(args.lpips_weight * d_lp3 + args.dists_weight * d_di3)
                be = abs(int(c[f'E3_{side}_byte_err']))
                ds = int(c[f'E3_{side}_scale_q8']) - s_base

                action_tuples.append((v0, v2, v3, v3_dist, base_be, be))
                e3_rate_res.append(-args.rate_weight * d_rt3)
                e3_abs_be.append(be)
                e3_abs_ds.append(abs(ds))
                if ds != 0:
                    e3_scale_changed += 1
                else:
                    n_same_s += 1
                    e2_vs_e3_diff_when_same_s = max(e2_vs_e3_diff_when_same_s, abs(v2 - v3))

    n_tot = len(action_tuples)
    tol_sens = {}
    for tol in (2, 4, 8):
        sub = [t for t in action_tuples if t[4] <= tol and t[5] <= tol]
        sub_v0 = [t[0] for t in sub]
        sub_v2 = [t[1] for t in sub]
        sub_v3j = [t[2] for t in sub]
        sub_v3d = [t[3] for t in sub]
        tol_sens[f'tol_{tol}B'] = {
            'n_actions_kept': len(sub),
            'frac_kept': float(len(sub) / n_tot) if n_tot else 0.0,
            'E0_vs_E3_J': _pair_vec_stats(sub_v0, sub_v3j),
            'E0_vs_E3_D': _pair_vec_stats(sub_v0, sub_v3d),
            'E2_vs_E3_J': _pair_vec_stats(sub_v2, sub_v3j),
            'E3_J_vs_E3_D': _pair_vec_stats(sub_v3j, sub_v3d),
        }

    all_v3j = [t[2] for t in action_tuples]
    all_v3d = [t[3] for t in action_tuples]
    p_dl, _ = _safe_pearson_flag(e0_dl, e1_dl)
    s_dl, _ = _safe_spearman_flag(e0_dl, e1_dl)
    p_dd, _ = _safe_pearson_flag(e0_dd, e1_dd)
    s_dd, _ = _safe_spearman_flag(e0_dd, e1_dd)
    p_dr, _ = _safe_pearson_flag(e0_dr, e1_dr)
    s_dr, _ = _safe_spearman_flag(e0_dr, e1_dr)
    p_jd, _ = _safe_pearson_flag(all_v3j, all_v3d)
    s_jd, _ = _safe_spearman_flag(all_v3j, all_v3d)

    return {
        'E0_vs_E1_components': {
            'd_lpips_pearson': p_dl, 'd_lpips_spearman': s_dl,
            'd_dists_pearson': p_dd, 'd_dists_spearman': s_dd,
            'd_rate_pearson': p_dr, 'd_rate_spearman': s_dr,
            'd_rate_mae': float(np.mean(np.abs(np.asarray(e0_dr) - np.asarray(e1_dr)))) if e0_dr else 0.0,
        },
        'E3_rate_matching_stats': {
            'n_actions': n_tot,
            'scale_changed_count': int(e3_scale_changed),
            'scale_changed_frac': float(e3_scale_changed / n_tot) if n_tot else 0.0,
            'mean_abs_delta_scale_q8': float(statistics.mean(e3_abs_ds)) if e3_abs_ds else 0.0,
            'max_abs_delta_scale_q8': int(max(e3_abs_ds)) if e3_abs_ds else 0,
            'mean_abs_byte_err': float(statistics.mean(e3_abs_be)) if e3_abs_be else 0.0,
            'max_abs_byte_err': int(max(e3_abs_be)) if e3_abs_be else 0,
            'frac_within_2B': float(sum(1 for x in e3_abs_be if x <= 2) / n_tot) if n_tot else 0.0,
            'frac_within_4B': float(sum(1 for x in e3_abs_be if x <= 4) / n_tot) if n_tot else 0.0,
            'frac_within_8B': float(sum(1 for x in e3_abs_be if x <= 8) / n_tot) if n_tot else 0.0,
            'E3_J_vs_E3_D_pearson': p_jd,
            'E3_J_vs_E3_D_spearman': s_jd,
            'E3_mean_abs_residual_rate_rd': float(np.mean(np.abs(e3_rate_res))) if e3_rate_res else 0.0,
            'E3_mean_abs_dist_rd': float(np.mean(np.abs(all_v3d))) if all_v3d else 0.0,
            'max_abs_E2_minus_E3_when_same_scale': float(e2_vs_e3_diff_when_same_s),
            'n_same_scale_actions': int(n_same_s),
            'byte_tolerance_sensitivity': tol_sens,
        },
        'transform_path_consistency': {
            'base_exceeds_clamp_frac_mean': float(statistics.mean(base_clamp_fracs)) if base_clamp_fracs else 0.0,
            'pert_triggers_clamp_frac_mean': float(statistics.mean(pert_clamp_fracs)) if pert_clamp_fracs else 0.0,
            'max_abs_u_base': float(max_abs_u_base),
            'max_abs_g_pert': float(max_abs_g_pert),
            'max_abs_u32_diff_probe_vs_compose': float(max(max_path_diffs)) if max_path_diffs else 0.0,
        },
    }


def build_subset_oracle_delta_u(sampled_coords, vm_vec, vp_vec, *, eps, eta, top_k, device):
    """严格仅在采样坐标子集上构造 8×8 联合增量 Δu（非采样位置恒为 0）。"""
    vm_grid = torch.full((1, 1, 8, 8), -1e9, device=device, dtype=torch.float32)
    vp_grid = torch.full((1, 1, 8, 8), -1e9, device=device, dtype=torch.float32)
    for (r, c), vm, vp in zip(sampled_coords, vm_vec, vp_vec, strict=True):
        vm_grid[0, 0, r, c] = float(vm)
        vp_grid[0, 0, r, c] = float(vp)
    return s35.action_values_to_delta_u(vm_grid, vp_grid, eps=eps, eta=eta, top_k=top_k, mode='argmax_gated')


def matched_random_on_subset(sampled_coords, du_ref, seed):
    """在完全相同的采样坐标子集内随机置换动作（保持激活数、正负号多重集与幅度完全一致）。"""
    vals = [float(du_ref[0, 0, r, c]) for (r, c) in sampled_coords]
    rng = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(len(vals), generator=rng).tolist()
    du_rand = torch.zeros_like(du_ref)
    for idx_dst, idx_src in enumerate(perm):
        r, c = sampled_coords[idx_dst]
        du_rand[0, 0, r, c] = vals[idx_src]
    return du_rand


@torch.no_grad()
def evaluate_frozen_predictors_alignment(args, prepared, selected_items, per_image_records):
    """零重训训练域诊断：冻结 Stage 35C 的 M1/M3（3 种子）在同 8 图 × 16 格上预测动作价值，比较对 E0/E1/E2/E3 的一致性。"""
    if not args.stage35c_ckpt_dir or not args.stage35c_ckpt_dir.is_dir():
        return None
    _, _, device, _, _, _ = prepared
    out = {'note': 'in_train_domain_label_alignment_diagnostic_NOT_out_of_sample_generalization', 'methods': {}}
    for m in ('M1', 'M3'):
        nets = []
        for s_idx in range(args.num_seeds):
            ckpt = args.stage35c_ckpt_dir / f'{m}_s{s_idx}.safetensors'
            if not ckpt.is_file():
                raise FileNotFoundError(f'缺少冻结权重: {ckpt}')
            head = s35.reload_deployment(ckpt, device).requires_grad_(False).eval()
            nets.append(head.delta_net)

        # 用 3 种子平均预测物理动作价值（同时统计各种子均值）
        aug_recs = []
        for it, rec in zip(selected_items, per_image_records, strict=True):
            h, z, p6 = it['h'].to(device), it['z'].to(device), it['prob6'].to(device)
            vms, vps = [], []
            for net in nets:
                vm_p, vp_p, _, _ = net.forward_physical_action_values(h, z, p6)
                vms.append(vm_p.cpu())
                vps.append(vp_p.cpu())
            vm_mean = torch.stack(vms, dim=0).mean(dim=0)
            vp_mean = torch.stack(vps, dim=0).mean(dim=0)
            aug_cells = []
            for c in rec['cells']:
                r, col = int(c['r']), int(c['c'])
                ac = dict(c)
                ac[f'pred_{m}_minus'] = float(vm_mean[0, 0, r, col])
                ac[f'pred_{m}_plus'] = float(vp_mean[0, 0, r, col])
                aug_cells.append(ac)
            aug_recs.append({'cells': aug_cells})

        out['methods'][m] = {
            f'pred_{m}_vs_{src}': compute_pair_alignment(aug_recs, f'pred_{m}', src)
            for src in SOURCES
        }
    return out


# ------------------------- 3. 主实验流程 -------------------------

def run_stage35e(args, prepared, train_items):
    _, model, device, metrics, lut, _ = prepared
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    selected_items = train_items[:args.n_images]
    seen = set()
    per_image_records = []
    oracle_rows = []
    cache_check_passed = False

    for img_idx, item in enumerate(selected_items):
        exp_dir = out_dir / f'img_{img_idx:02d}_{Path(item["name"]).stem}'
        rng = torch.Generator().manual_seed(args.seed + 35500 + img_idx)
        flat_indices = sorted(torch.randperm(64, generator=rng)[:args.n_coords].tolist())
        sampled_coords = [[int(r), int(c)] for r, c in (divmod(int(fi), 8) for fi in flat_indices)]

        rec_path = exp_dir / 'record.json'
        if args.resume and rec_path.is_file():
            cached_rec = json.loads(rec_path.read_text())
            pr = cached_rec.get('probe_record', {})
            orow = cached_rec.get('oracle_row', {})
            if (pr.get('image') == item['name']
                    and pr.get('sampled_coords') == sampled_coords
                    and len(pr.get('cells', [])) == args.n_coords):
                per_image_records.append(pr)
                oracle_rows.append(orow)
                print(f'[35E-Resume {img_idx+1:2d}/{len(selected_items)}] 复用已落盘 {item["name"]}', flush=True)
                continue

        if exp_dir.exists():
            shutil.rmtree(exp_dir)
        exp = s35.crop_experiment(sub_args, prepared, item, exp_dir, seen)
        u_base = item['base_grid'].to(device).float()
        u32_base = s32.expand8(u_base)
        uniform_cache = {}

        # 1) 基准评估：E1 (s=0, 0B) 与 E2/E3 (s=s*(u_base), 2B)
        b_e1, tr_b1 = measure_oracle_cached(
            args, exp, 'base_E1_0B', u32_base, overhead=0, uniform_cache=uniform_cache, fixed_scale=0, keep_bin=(img_idx == 0))
        b_e23, tr_b23 = measure_oracle_cached(
            args, exp, 'base_E23_2B', u32_base, overhead=2, uniform_cache=uniform_cache, fixed_scale=None, keep_bin=(img_idx == 0))
        s_star_base = int(b_e23['scale_q8'])
        base_log2_0 = tr_b1['delta'].float().log2()
        base_log2_2 = tr_b23['delta'].float().log2()

        # 首图强断言：验证无缓存 vs 缓存（零动作 + 首个非零动作缓存命中路径）的 .bin 字节、trace 与指标完全一致
        if img_idx == 0:
            ref_b0, tr_ref0 = s33.measure_compact_with_trace(args, exp, 'ref_uncached_0B', 'oracle', u32_base, 0)
            ref_b2, tr_ref2 = s33.measure_compact_with_trace(args, exp, 'ref_uncached_2B', 'oracle', u32_base, 2)
            assert (exp.out / 'ref_uncached_0B.bin').read_bytes() == (exp.out / 'base_E1_0B.bin').read_bytes()
            assert (exp.out / 'ref_uncached_2B.bin').read_bytes() == (exp.out / 'base_E23_2B.bin').read_bytes()
            s33.assert_oracle_hz_equivalence(ref_b0, tr_ref0, b_e1, tr_b1, '35E:cache_check_0B')
            s33.assert_oracle_hz_equivalence(ref_b2, tr_ref2, b_e23, tr_b23, '35E:cache_check_2B')
            assert abs(ref_b0['symbol_change'] - b_e1['symbol_change']) < 1e-12
            assert abs(ref_b2['symbol_change'] - b_e23['symbol_change']) < 1e-12

            # 非零动作缓存命中路径验证 + E0 代理实时抽验
            r0, c0 = sampled_coords[0]
            g_chk = u_base.clone()
            g_chk[0, 0, r0, c0] += args.fd_eps
            u32_chk = s32.expand8(g_chk)
            c_hit0, tr_ch0 = measure_oracle_cached(
                args, exp, 'chk_hit_nz_0B', u32_chk, overhead=0, uniform_cache=uniform_cache, fixed_scale=0, keep_bin=True)
            assert c_hit0['uniform_cache_hit'], '预期 0B 非零动作命中 uniform_cache！'
            u_nz0, tr_unz0 = s33.measure_compact_with_trace(args, exp, 'chk_uncached_nz_0B', 'oracle', u32_chk, 0)
            assert (exp.out / 'chk_hit_nz_0B.bin').read_bytes() == (exp.out / 'chk_uncached_nz_0B.bin').read_bytes()
            s33.assert_oracle_hz_equivalence(u_nz0, tr_unz0, c_hit0, tr_ch0, '35E:cache_hit_nz_0B')
            assert abs(u_nz0['symbol_change'] - c_hit0['symbol_change']) < 1e-12

            c_hit2, tr_ch2 = measure_oracle_cached(
                args, exp, 'chk_hit_nz_2B', u32_chk, overhead=2, uniform_cache=uniform_cache, fixed_scale=None, keep_bin=True)
            u_nz2, tr_unz2 = s33.measure_compact_with_trace(args, exp, 'chk_uncached_nz_2B', 'oracle', u32_chk, 2)
            assert (exp.out / 'chk_hit_nz_2B.bin').read_bytes() == (exp.out / 'chk_uncached_nz_2B.bin').read_bytes()
            s33.assert_oracle_hz_equivalence(u_nz2, tr_unz2, c_hit2, tr_ch2, '35E:cache_hit_nz_2B')
            assert abs(u_nz2['symbol_change'] - c_hit2['symbol_change']) < 1e-12
            for fn in ('base_E1_0B.bin', 'base_E23_2B.bin', 'ref_uncached_0B.bin', 'ref_uncached_2B.bin',
                       'chk_hit_nz_0B.bin', 'chk_uncached_nz_0B.bin', 'chk_hit_nz_2B.bin', 'chk_uncached_nz_2B.bin'):
                (exp.out / fn).unlink(missing_ok=True)

            ev_b = s32.eval_real_hard_objective(args, model, metrics, lut, exp.ref, exp.source, u_base)
            ev_p = s32.eval_real_hard_objective(args, model, metrics, lut, exp.ref, exp.source, g_chk)
            v_live = float(ev_b['total'] - ev_p['total'])
            v_cache = float(item['v_plus'][0, 0, r0, c0])
            if abs(v_live - v_cache) > 1e-5:
                raise RuntimeError(f'E0 缓存抽验不一致: live={v_live:.7f} vs cache={v_cache:.7f}')
            cache_check_passed = True
            print(f'[35E-Check] .bin bit-exact cache check (base + non-zero hit={c_hit0["uniform_cache_hit"]}/{c_hit2["uniform_cache_hit"]}) '
                  f'& E0 spot-check (diff={abs(v_live-v_cache):.2e}) PASSED!', flush=True)

        # 2) 逐采样坐标测量 E0 / E1 / E2 / E3，并审计单格探测 vs compose_residual_grid8 路径一致性
        cells = []
        d_comp = item['delta_comp']
        n_pert_clamped = 0
        max_abs_g_pert_img = 0.0
        max_u32_diff_img = 0.0
        base_exceeds_frac = float((u_base.abs() > 0.5).float().mean())
        max_abs_u_base_img = float(u_base.abs().max())

        for loc_i, (r, c) in enumerate(sampled_coords):
            cell = {
                'local_idx': loc_i, 'flat_idx': int(r * 8 + c), 'r': int(r), 'c': int(c),
                'E0_minus': float(item['v_minus'][0, 0, r, c]),
                'E0_plus': float(item['v_plus'][0, 0, r, c]),
                'E0_minus_d_lpips': float(d_comp[0, 0, 0, r, c]),
                'E0_plus_d_lpips': float(d_comp[0, 0, 1, r, c]),
                'E0_minus_d_dists': float(d_comp[0, 1, 0, r, c]),
                'E0_plus_d_dists': float(d_comp[0, 1, 1, r, c]),
                'E0_minus_d_rate': float(d_comp[0, 2, 0, r, c]),
                'E0_plus_d_rate': float(d_comp[0, 2, 1, r, c]),
            }
            for side, sign in (('minus', -1.0), ('plus', +1.0)):
                du_single = torch.zeros_like(u_base)
                du_single[0, 0, r, c] = sign * args.fd_eps
                g_pert = u_base + du_single
                u32_pert = s32.expand8(g_pert)
                u32_comp = s32.expand8(s35.compose_residual_grid8(u_base, du_single, clamp_val=0.5))
                if bool((g_pert.abs() > 0.5).any()):
                    n_pert_clamped += 1
                max_abs_g_pert_img = max(max_abs_g_pert_img, float(g_pert.abs().max()))
                max_u32_diff_img = max(max_u32_diff_img, float((u32_pert - u32_comp).abs().max()))

                r_e1, _ = measure_oracle_cached(
                    args, exp, f'p_{loc_i}_{side}_E1', u32_pert,
                    overhead=0, uniform_cache=uniform_cache, fixed_scale=0, keep_bin=False)
                r_e2, _ = measure_oracle_cached(
                    args, exp, f'p_{loc_i}_{side}_E2', u32_pert,
                    overhead=2, uniform_cache=uniform_cache, fixed_scale=s_star_base, keep_bin=False)
                r_e3, _ = measure_oracle_cached(
                    args, exp, f'p_{loc_i}_{side}_E3', u32_pert,
                    overhead=2, uniform_cache=uniform_cache, fixed_scale=None, keep_bin=False)

                v_e1_tot = float(b_e1['rd_stream_total'] - r_e1['rd_stream_total'])
                v_e1_y = float(b_e1['rd_stream_y'] - r_e1['rd_stream_y'])
                assert abs(v_e1_tot - v_e1_y) < 1e-10
                v_e2_tot = float(b_e23['rd_stream_total'] - r_e2['rd_stream_total'])
                v_e3_tot = float(b_e23['rd_stream_total'] - r_e3['rd_stream_total'])

                cell.update({
                    f'E1_{side}': v_e1_tot,
                    f'E1_{side}_d_lpips': float(r_e1['lpips'] - b_e1['lpips']),
                    f'E1_{side}_d_dists': float(r_e1['dists'] - b_e1['dists']),
                    f'E1_{side}_d_rate': float((r_e1['actual_bytes'] - b_e1['actual_bytes']) * 8.0 / (512 * 512)),
                    f'E1_{side}_d_bytes': int(r_e1['actual_bytes'] - b_e1['actual_bytes']),

                    f'E2_{side}': v_e2_tot,
                    f'E2_{side}_d_lpips': float(r_e2['lpips'] - b_e23['lpips']),
                    f'E2_{side}_d_dists': float(r_e2['dists'] - b_e23['dists']),
                    f'E2_{side}_d_rate_total': float((r_e2['actual_bytes'] - b_e23['actual_bytes']) * 8.0 / (512 * 512)),
                    f'E2_{side}_d_bytes': int(r_e2['actual_bytes'] - b_e23['actual_bytes']),

                    f'E3_{side}': v_e3_tot,
                    f'E3_{side}_d_lpips': float(r_e3['lpips'] - b_e23['lpips']),
                    f'E3_{side}_d_dists': float(r_e3['dists'] - b_e23['dists']),
                    f'E3_{side}_d_rate_total': float((r_e3['actual_bytes'] - b_e23['actual_bytes']) * 8.0 / (512 * 512)),
                    f'E3_{side}_scale_q8': int(r_e3['scale_q8']),
                    f'E3_{side}_actual_bytes': int(r_e3['actual_bytes']),
                    f'E3_{side}_byte_err': int(r_e3['byte_err']),
                })
            cells.append(cell)

        # 3) 同采样坐标子集上的联合动作 Oracle 对照（E0 / E1 / E2 / E3 + 匹配随机对照）
        orow = {
            'image': item['name'],
            'native': exp.native_row,
            'upd0_0': {**b_e1, 'effective_delta_std_32_vs_upd0': 0.0, 'active_count': 0},
            'upd0_2': {**b_e23, 'effective_delta_std_32_vs_upd0': 0.0, 'active_count': 0},
        }
        du_cache = {}
        for src in SOURCES:
            vm_vec = [c[f'{src}_minus'] for c in cells]
            vp_vec = [c[f'{src}_plus'] for c in cells]
            for pname, tk, eta in ORACLE_POLICIES:
                du = build_subset_oracle_delta_u(sampled_coords, vm_vec, vp_vec, eps=args.fd_eps, eta=eta, top_k=tk, device=device)
                du_cache[(src, pname)] = du
                u_joint = s35.compose_residual_grid8(u_base, du, clamp_val=0.5)
                u32_joint = s32.expand8(u_joint)
                n_act = int((du != 0).sum())
                for ov in (0, 2):
                    r_j, tr_j = measure_oracle_cached(
                        args, exp, f'ora_{src}_{pname}_{ov}', u32_joint,
                        overhead=ov, uniform_cache=uniform_cache, fixed_scale=(0 if ov == 0 else None), keep_bin=False)
                    ref_log2 = base_log2_0 if ov == 0 else base_log2_2
                    r_j['effective_delta_std_32_vs_upd0'] = float((tr_j['delta'].float().log2() - ref_log2).std(unbiased=False))
                    r_j['active_count'] = n_act
                    orow[f'ora_{src}_{pname}_{ov}'] = r_j

        for ref_src in ('E0', 'E3'):
            du_ref = du_cache[(ref_src, PRIMARY_ORACLE_POLICY)]
            du_rand = matched_random_on_subset(sampled_coords, du_ref, seed=args.seed + 35600 + img_idx * 10 + (0 if ref_src == 'E0' else 1))
            u32_rand = s32.expand8(s35.compose_residual_grid8(u_base, du_rand, clamp_val=0.5))
            n_act = int((du_rand != 0).sum())
            for ov in (0, 2):
                r_r, tr_r = measure_oracle_cached(
                    args, exp, f'rand_match_{ref_src}_{PRIMARY_ORACLE_POLICY}_{ov}', u32_rand,
                    overhead=ov, uniform_cache=uniform_cache, fixed_scale=(0 if ov == 0 else None), keep_bin=False)
                ref_log2 = base_log2_0 if ov == 0 else base_log2_2
                r_r['effective_delta_std_32_vs_upd0'] = float((tr_r['delta'].float().log2() - ref_log2).std(unbiased=False))
                r_r['active_count'] = n_act
                orow[f'rand_match_{ref_src}_{PRIMARY_ORACLE_POLICY}_{ov}'] = r_r

        rec = {
            'img_idx': img_idx,
            'image': item['name'],
            'crop_meta': {k: item['meta'][k] for k in ('name', 'x', 'y', 'crop_seed', 'idx')},
            'sampled_coords': sampled_coords,
            'baselines': {'native': exp.native_row, 'E1_0B': b_e1, 'E2_E3_2B': b_e23},
            'transform_check': {
                'base_exceeds_clamp_frac': base_exceeds_frac,
                'pert_triggers_clamp_frac': float(n_pert_clamped / (2 * len(sampled_coords))),
                'max_abs_u_base': max_abs_u_base_img,
                'max_abs_g_pert': max_abs_g_pert_img,
                'max_abs_u32_diff_probe_vs_compose': max_u32_diff_img,
            },
            'cells': cells,
        }
        per_image_records.append(rec)
        oracle_rows.append(orow)
        s31.save_atomic(rec_path, {'probe_record': rec, 'oracle_row': orow})

        p03, _ = _safe_pearson_flag([c['E0_minus'] for c in cells] + [c['E0_plus'] for c in cells],
                                    [c['E3_minus'] for c in cells] + [c['E3_plus'] for c in cells])
        p03_s = f'{p03:+.3f}' if p03 is not None else '  nan'
        print(f"[35E {img_idx+1:2d}/{len(selected_items)}] {item['name']} s*={s_star_base:+d} "
              f"r(E0,E3)={p03_s} | 2B {PRIMARY_ORACLE_POLICY}: upd0={b_e23['rd_stream_total']:.5f} "
              f"E0={orow[f'ora_E0_{PRIMARY_ORACLE_POLICY}_2']['rd_stream_total']:.5f} "
              f"E1={orow[f'ora_E1_{PRIMARY_ORACLE_POLICY}_2']['rd_stream_total']:.5f} "
              f"E2={orow[f'ora_E2_{PRIMARY_ORACLE_POLICY}_2']['rd_stream_total']:.5f} "
              f"E3={orow[f'ora_E3_{PRIMARY_ORACLE_POLICY}_2']['rd_stream_total']:.5f} "
              f"randE3={orow[f'rand_match_E3_{PRIMARY_ORACLE_POLICY}_2']['rd_stream_total']:.5f}",
              flush=True)

        del exp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4) 汇总相关性、分项诊断、Oracle 统计与可选冻结 M1/M3 预测一致性诊断
    pair_alignments = {f'{a}_vs_{b}': compute_pair_alignment(per_image_records, a, b) for a, b in PAIR_COMPARISONS}
    comp_diag = compute_component_diagnostics(per_image_records, args)

    labels = ['native', 'upd0_0', 'upd0_2']
    for src in SOURCES:
        for pname, _, _ in ORACLE_POLICIES:
            labels.extend([f'ora_{src}_{pname}_0', f'ora_{src}_{pname}_2'])
    for ref_src in ('E0', 'E3'):
        labels.extend([f'rand_match_{ref_src}_{PRIMARY_ORACLE_POLICY}_0', f'rand_match_{ref_src}_{PRIMARY_ORACLE_POLICY}_2'])

    oracle_means = {}
    for lbl in labels:
        m = s33.average_metric_rows([r[lbl] for r in oracle_rows])
        if all('effective_delta_std_32_vs_upd0' in r[lbl] for r in oracle_rows):
            m['effective_delta_std_32_vs_upd0'] = float(statistics.mean(r[lbl]['effective_delta_std_32_vs_upd0'] for r in oracle_rows))
            m['active_count_mean'] = float(statistics.mean(r[lbl]['active_count'] for r in oracle_rows))
        oracle_means[lbl] = m
    oracle_byte_stats = {lbl: s33.byte_error_summary(oracle_rows, lbl, args.byte_tolerance) for lbl in labels if lbl != 'native'}

    oracle_paired = {}
    for ov in ('0', '2'):
        for pname, _, _ in ORACLE_POLICIES:
            for a, b in (('E3', 'E0'), ('E3', 'E1'), ('E3', 'E2'), ('E2', 'E1'), ('E1', 'E0')):
                k_a, k_b = f'ora_{a}_{pname}_{ov}', f'ora_{b}_{pname}_{ov}'
                p = s34.paired_with_rd_total(oracle_rows, k_a, k_b, None)
                p['delta_active_count_mean'] = float(oracle_means[k_a]['active_count_mean'] - oracle_means[k_b]['active_count_mean'])
                p['delta_eff_std32_mean'] = float(
                    oracle_means[k_a]['effective_delta_std_32_vs_upd0'] - oracle_means[k_b]['effective_delta_std_32_vs_upd0']
                )
                oracle_paired[f'{k_a}__{k_b}'] = p
            for src in SOURCES:
                k_a, k_b = f'ora_{src}_{pname}_{ov}', f'upd0_{ov}'
                oracle_paired[f'{k_a}__{k_b}'] = s34.paired_with_rd_total(oracle_rows, k_a, k_b, None)
        for ref_src in ('E0', 'E3'):
            k_a = f'ora_{ref_src}_{PRIMARY_ORACLE_POLICY}_{ov}'
            k_b = f'rand_match_{ref_src}_{PRIMARY_ORACLE_POLICY}_{ov}'
            oracle_paired[f'{k_a}__{k_b}'] = s34.paired_with_rd_total(oracle_rows, k_a, k_b, None)

    pred_alignment = evaluate_frozen_predictors_alignment(args, prepared, selected_items, per_image_records)

    summary = {
        'protocol': {
            'n_images': len(selected_items),
            'n_coords_per_image': int(args.n_coords),
            'total_actions_per_source': int(len(selected_items) * args.n_coords * 2),
            'fd_eps': float(args.fd_eps),
            'images': [it['name'] for it in selected_items],
            'sources': list(SOURCES),
            'primary_oracle_comparison': {
                'policy': PRIMARY_ORACLE_POLICY,
                'overhead': 2,
                'key_E3_vs_E0': f'ora_E3_{PRIMARY_ORACLE_POLICY}_2__ora_E0_{PRIMARY_ORACLE_POLICY}_2',
                'key_E3_vs_upd0': f'ora_E3_{PRIMARY_ORACLE_POLICY}_2__upd0_2',
                'key_E3_vs_rand': f'ora_E3_{PRIMARY_ORACLE_POLICY}_2__rand_match_E3_{PRIMARY_ORACLE_POLICY}_2',
            },
            'oracle_policies': [{'name': n, 'top_k': tk, 'eta': eta} for n, tk, eta in ORACLE_POLICIES],
            'cache_bit_exact_verified_on_img0': bool(cache_check_passed),
        },
        'pair_alignments': pair_alignments,
        'component_diagnostics': comp_diag,
        'oracle_means': oracle_means,
        'oracle_byte_stats': oracle_byte_stats,
        'oracle_paired': oracle_paired,
        'frozen_predictor_alignment_train_domain': pred_alignment,
    }
    s31.save_atomic(out_dir / 'actions_raw.json', {'per_image_records': per_image_records, 'oracle_rows': oracle_rows})
    s31.save_atomic(out_dir / 'summary.json', summary)
    print('[35E ALIGNMENT SUMMARY]', json.dumps(pair_alignments, indent=2), flush=True)
    print('STAGE 35E COMPLETE', flush=True)
    return summary


# ------------------------- 4. CLI 与入口 -------------------------

def validate_args(parser, args):
    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if not (args.teacher_bank_dir / 'manifest.json').is_file():
        parser.error(f'教师库缺少 manifest.json: {args.teacher_bank_dir}')
    if not args.ckpt_antithetic.is_file():
        parser.error(f'--ckpt-antithetic 不存在: {args.ckpt_antithetic}')
    if args.n_images < 1 or args.n_images > 64 or args.n_coords < 1 or args.n_coords > 64:
        parser.error('--n-images 和 --n-coords 必须在 [1, 64] 之间')
    if args.output.exists() and not args.resume:
        parser.error('输出目录已存在（如需断点续跑请加 --resume）')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest',
                'teacher-bank-dir', 'ckpt-antithetic', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--stage35c-ckpt-dir', type=Path, help='可选：加载冻结 Stage 35C M1/M3 权重做训练域预测一致性诊断')
    parser.add_argument('--num-seeds', type=int, default=3)
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=1.8)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--lpips-weight', type=float, default=1.0)
    parser.add_argument('--dists-weight', type=float, default=1.0)
    parser.add_argument('--rate-weight', type=float)
    parser.add_argument('--fd-eps', type=float, default=0.03)
    parser.add_argument('--teacher-std', type=float, default=0.025)
    parser.add_argument('--teacher-std-candidates', type=str, default='0.005,0.01,0.02,0.025,0.04,0.06')
    parser.add_argument('--n-images', type=int, default=8)
    parser.add_argument('--n-coords', type=int, default=16)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.teacher_start = 'warm'
    validate_args(parser, args)

    fingerprints = s34.compute_fingerprints(args)
    prepared = free.prepare(args)
    splits, _, _, _, _, _ = prepared

    train_items, _ = s35.load_and_verify_action_dataset(
        args.teacher_bank_dir, args.teacher_bank_dir / 'manifest.json',
        args, fingerprints, splits, expected_role='train_only',
    )

    args.output.mkdir(parents=True, exist_ok=args.resume)
    cfg_path = args.output / 'config.json'
    new_cfg = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'fingerprints': fingerprints,
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
    }
    if args.resume and cfg_path.is_file():
        old_cfg = json.loads(cfg_path.read_text())
        for key in ('fingerprints', 'n_images', 'n_coords', 'fd_eps', 'seed'):
            if old_cfg.get(key) != new_cfg.get(key):
                raise RuntimeError(f'--resume 配置校验失败 ({key} 不一致)，拒绝混用旧断点目录！')
    else:
        s31.save_atomic(cfg_path, new_cfg)

    run_stage35e(args, prepared, train_items)


if __name__ == '__main__':
    main()
