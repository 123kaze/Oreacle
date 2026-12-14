#!/usr/bin/env python3
"""第 35E 阶段：码率约束下的真实量化动作价值诊断（E0 -> E1 -> E2 -> E3 递进消融 + 同子集 Oracle 联合对照）。

核心科学问题：
  在 35D 中，连续幅度策略 D1 在 0B 下显著优于 D0（15/20, CI 不跨零），但在 2B 等字节协议下增益缩小。
  现有动作价值标签（E0）测自固定 s=0 + 估计码率 + 浮点 RGB；真实 2B 部署会执行全局尺度重匹配 s*(u)。
  究竟是代理误差（E0->E1）、工作点变化（E1->E2），还是动作后的全局码率重匹配（E2->E3）主导了价值偏移？
  以及：用 E3 真实等码率动作价值指导的联合动作，是否真的在真实 2B 完整码流 RD 上优于 E0？

四组递进动作价值口径（相同原图、相同 base_grid、相同随机采样坐标、相同 ±ε=±0.03 扰动）：
- E0：已有缓存标签（fixed_s0 + estimated_bpp_hard_y + float RGB01）
- E1：固定 s=0（0B 协议），真实算术编码码流 + RGB8 失真
- E2：固定基础地图最优 2B 尺度 s*(u_base)，动作后不重搜尺度，真实码流 + RGB8 失真
- E3：每个动作执行后重新搜索 2B 最优全局尺度 s*(u_pert)，真实完整码流 RD 价值

工程与严谨约束：
- 零新网络、零重训、零大批量新教师、绝不触碰 20 张开发验证图与 Kodak/CLIC。
- 使用按 (exp, scale) 缓存的 uniform 编码轨迹加速 symbol_change 统计，首图强断言与原始无缓存实现比特级完全一致。
- 保存全部逐图、逐动作原始记录（actions_raw.json）及汇总统计（summary.json），支持独立复算。
"""

import argparse
import importlib.util
import json
import math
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
    if scale not in uniform_cache:
        uniform_cache[scale] = exp.encode('uniform', None, scale)[1]
    ref_trace = uniform_cache[scale]
    sym_changed = sum(int((a != b).sum()) for a, b in zip(trace['symbols'], ref_trace['symbols'], strict=True))
    sym_total = sum(a.numel() for a in trace['symbols'])
    row.update(
        scale_q8=int(scale),
        overhead=int(overhead),
        trials=int(trials),
        roundtrip_exact=True,
        effective_std=float(delta.log2().std(unbiased=False)),
        levels=int(delta.unique().numel()),
        active=float((delta != ref_trace['delta'].float()).float().mean()),
        symbol_change=float(sym_changed / sym_total),
        byte_err=int(row['actual_bytes'] - exp.target),
    )
    row.update(s32.stream_rd(args, row))
    return row, trace


# ------------------------- 2. 统计与一致性分析工具 -------------------------

def _safe_pearson(a, b):
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.size < 2 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _safe_spearman(a, b):
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.size < 2:
        return 0.0
    rx = s35._average_ranks_np(x)
    ry = s35._average_ranks_np(y)
    return _safe_pearson(rx, ry)


def _best_action_3way(vm, vp):
    """与 Stage 35 argmax_gated 一致的三元最优动作：-1 / 0 / +1。"""
    if max(vm, vp) <= 0.0 or vm == vp:
        return 0
    return 1 if vp > vm else -1


def _topk_pos_indices(cells, key_m, key_p, k):
    """按 max(V-, V+) 选出严格 >0 的前 K 个采样坐标（返回局部索引集合 0..n_coords-1）。"""
    scored = []
    for j, cell in enumerate(cells):
        bv = max(float(cell[key_m]), float(cell[key_p]))
        if bv > 0.0:
            scored.append((bv, j))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return {j for _, j in scored[:min(int(k), len(scored))]}


def compute_pair_alignment(per_image_records, src_a, src_b):
    """计算两个动作价值口径 (src_a, src_b) 之间的全套相关性、符号一致、方向一致与 Top-K 重合率。"""
    va_all, vb_all = [], []
    da_all, db_all = [], []
    both_pos = a_only = b_only = both_nonpos = 0
    agree_3way = 0
    agree_2way = 0
    n_2way = 0
    n_cells = 0

    img_pearsons, img_spearmans = [], []
    img_diff_pearsons, img_diff_spearmans = [], []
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
        img_pearsons.append(_safe_pearson(va_img, vb_img))
        img_spearmans.append(_safe_spearman(va_img, vb_img))
        img_diff_pearsons.append(_safe_pearson(da_img, db_img))
        img_diff_spearmans.append(_safe_spearman(da_img, db_img))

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
    return {
        'n_images': len(per_image_records),
        'n_cells': n_cells,
        'n_actions': n_actions,
        'action_pearson_pooled': _safe_pearson(va_all, vb_all),
        'action_spearman_pooled': _safe_spearman(va_all, vb_all),
        'action_pearson_per_img_mean': float(statistics.mean(img_pearsons)),
        'action_spearman_per_img_mean': float(statistics.mean(img_spearmans)),
        'diff_pearson_pooled': _safe_pearson(da_all, db_all),
        'diff_spearman_pooled': _safe_spearman(da_all, db_all),
        'diff_pearson_per_img_mean': float(statistics.mean(img_diff_pearsons)),
        'diff_spearman_per_img_mean': float(statistics.mean(img_diff_spearmans)),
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


def compute_component_diagnostics(per_image_records, args):
    """拆解 E0->E1 的失真/码率代理误差，以及 E2->E3 的全局尺度漂移与残余字节误差。"""
    e0_dl, e1_dl, e0_dd, e1_dd, e0_dr, e1_dr = [], [], [], [], [], []
    e2_v, e3_v, e3_dist_v, e3_rate_res = [], [], [], []
    e3_abs_be, e3_abs_ds = [], []
    e3_scale_changed = 0
    e2_vs_e3_diff_when_same_s = 0.0
    n_same_s = 0

    for rec in per_image_records:
        s_base = int(rec['baselines']['E2_E3_2B']['scale_q8'])
        for c in rec['cells']:
            for side in ('minus', 'plus'):
                e0_dl.append(float(c[f'E0_{side}_d_lpips']))
                e1_dl.append(float(c[f'E1_{side}_d_lpips']))
                e0_dd.append(float(c[f'E0_{side}_d_dists']))
                e1_dd.append(float(c[f'E1_{side}_d_dists']))
                e0_dr.append(float(c[f'E0_{side}_d_rate']))
                e1_dr.append(float(c[f'E1_{side}_d_rate']))

                v2 = float(c[f'E2_{side}'])
                v3 = float(c[f'E3_{side}'])
                d_lp3 = float(c[f'E3_{side}_d_lpips'])
                d_di3 = float(c[f'E3_{side}_d_dists'])
                d_rt3 = float(c[f'E3_{side}_d_rate_total'])
                v3_dist = -(args.lpips_weight * d_lp3 + args.dists_weight * d_di3)
                e2_v.append(v2)
                e3_v.append(v3)
                e3_dist_v.append(v3_dist)
                e3_rate_res.append(-args.rate_weight * d_rt3)

                be = abs(int(c[f'E3_{side}_byte_err']))
                ds = int(c[f'E3_{side}_scale_q8']) - s_base
                e3_abs_be.append(be)
                e3_abs_ds.append(abs(ds))
                if ds != 0:
                    e3_scale_changed += 1
                else:
                    n_same_s += 1
                    e2_vs_e3_diff_when_same_s = max(e2_vs_e3_diff_when_same_s, abs(v2 - v3))

    n_tot = len(e3_abs_be)
    return {
        'E0_vs_E1_components': {
            'd_lpips_pearson': _safe_pearson(e0_dl, e1_dl),
            'd_lpips_spearman': _safe_spearman(e0_dl, e1_dl),
            'd_dists_pearson': _safe_pearson(e0_dd, e1_dd),
            'd_dists_spearman': _safe_spearman(e0_dd, e1_dd),
            'd_rate_pearson': _safe_pearson(e0_dr, e1_dr),
            'd_rate_spearman': _safe_spearman(e0_dr, e1_dr),
            'd_rate_mae': float(np.mean(np.abs(np.asarray(e0_dr) - np.asarray(e1_dr)))),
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
            'E3_total_vs_dist_only_pearson': _safe_pearson(e3_v, e3_dist_v),
            'E3_total_vs_dist_only_spearman': _safe_spearman(e3_v, e3_dist_v),
            'E3_mean_abs_residual_rate_rd': float(np.mean(np.abs(e3_rate_res))) if e3_rate_res else 0.0,
            'E3_mean_abs_dist_rd': float(np.mean(np.abs(e3_dist_v))) if e3_dist_v else 0.0,
            'max_abs_E2_minus_E3_when_same_scale': float(e2_vs_e3_diff_when_same_s),
            'n_same_scale_actions': int(n_same_s),
        },
    }


def build_subset_oracle_delta_u(sampled_coords, vm_vec, vp_vec, *, eps, eta, top_k, device):
    """严格仅在 16 个采样坐标子集上构造 8×8 联合增量 Δu（非采样位置恒为 0）。"""
    vm_grid = torch.full((1, 1, 8, 8), -1e9, device=device, dtype=torch.float32)
    vp_grid = torch.full((1, 1, 8, 8), -1e9, device=device, dtype=torch.float32)
    for (r, c), vm, vp in zip(sampled_coords, vm_vec, vp_vec, strict=True):
        vm_grid[0, 0, r, c] = float(vm)
        vp_grid[0, 0, r, c] = float(vp)
    return s35.action_values_to_delta_u(vm_grid, vp_grid, eps=eps, eta=eta, top_k=top_k, mode='argmax_gated')


def matched_random_on_subset(sampled_coords, du_ref, seed):
    """在完全相同的 16 个采样坐标子集内随机置换非零动作（保持激活数、正负号多重集与幅度完全一致）。"""
    vals = [float(du_ref[0, 0, r, c]) for (r, c) in sampled_coords]
    rng = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(len(vals), generator=rng).tolist()
    du_rand = torch.zeros_like(du_ref)
    for idx_dst, idx_src in enumerate(perm):
        r, c = sampled_coords[idx_dst]
        du_rand[0, 0, r, c] = vals[idx_src]
    return du_rand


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

    for img_idx, item in enumerate(selected_items):
        exp_dir = out_dir / f'img_{img_idx:02d}_{Path(item["name"]).stem}'
        if exp_dir.exists():
            shutil.rmtree(exp_dir)
        exp = s35.crop_experiment(sub_args, prepared, item, exp_dir, seen)
        u_base = item['base_grid'].to(device).float()
        u32_base = s32.expand8(u_base)
        uniform_cache = {}

        # 固定随机种子采样 n_coords 个互异 8×8 坐标（绝不事后挑选）
        rng = torch.Generator().manual_seed(args.seed + 35500 + img_idx)
        flat_indices = sorted(torch.randperm(64, generator=rng)[:args.n_coords].tolist())
        sampled_coords = [divmod(int(fi), 8) for fi in flat_indices]

        # 1) 基准评估：E1 (s=0, 0B) 与 E2/E3 (s=s*(u_base), 2B)
        b_e1, tr_b1 = measure_oracle_cached(
            args, exp, 'base_E1_0B', u32_base, overhead=0, uniform_cache=uniform_cache, fixed_scale=0, keep_bin=(img_idx == 0))
        b_e23, tr_b23 = measure_oracle_cached(
            args, exp, 'base_E23_2B', u32_base, overhead=2, uniform_cache=uniform_cache, fixed_scale=None, keep_bin=(img_idx == 0))
        s_star_base = int(b_e23['scale_q8'])
        base_log2_0 = tr_b1['delta'].float().log2()
        base_log2_2 = tr_b23['delta'].float().log2()

        # 首图强断言：验证 uniform 缓存实现与原始 s33.measure_compact_with_trace 比特级完全一致，并抽验 E0 代理口径一致
        if img_idx == 0:
            ref_b0, tr_ref0 = s33.measure_compact_with_trace(args, exp, 'ref_uncached_0B', 'oracle', u32_base, 0)
            ref_b2, tr_ref2 = s33.measure_compact_with_trace(args, exp, 'ref_uncached_2B', 'oracle', u32_base, 2)
            s33.assert_oracle_hz_equivalence(ref_b0, tr_ref0, b_e1, tr_b1, '35E:cache_check_0B')
            s33.assert_oracle_hz_equivalence(ref_b2, tr_ref2, b_e23, tr_b23, '35E:cache_check_2B')
            assert abs(ref_b0['symbol_change'] - b_e1['symbol_change']) < 1e-12
            assert abs(ref_b2['symbol_change'] - b_e23['symbol_change']) < 1e-12

            # 抽验首个采样坐标的 E0 代理动作价值与实时计算完全一致
            r0, c0 = sampled_coords[0]
            g_chk = u_base.clone()
            g_chk[0, 0, r0, c0] += args.fd_eps
            ev_b = s32.eval_real_hard_objective(args, model, metrics, lut, exp.ref, exp.source, u_base)
            ev_p = s32.eval_real_hard_objective(args, model, metrics, lut, exp.ref, exp.source, g_chk)
            v_live = float(ev_b['total'] - ev_p['total'])
            v_cache = float(item['v_plus'][0, 0, r0, c0])
            if abs(v_live - v_cache) > 1e-5:
                raise RuntimeError(f'E0 缓存抽验不一致: live={v_live:.7f} vs cache={v_cache:.7f}')
            print(f'[35E-Check] uniform cache bit-exact (0B+2B) & E0 proxy spot-check (diff={abs(v_live-v_cache):.2e}) PASSED!',
                  flush=True)

        # 2) 逐采样坐标测量 E0 / E1 / E2 / E3 四种口径的动作价值
        cells = []
        d_comp = item['delta_comp']  # [1, 3, 2, 8, 8] -> (lpips, dists, rate) × (minus, plus)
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
                g_pert = u_base.clone()
                g_pert[0, 0, r, c] += sign * args.fd_eps
                u32_pert = s32.expand8(g_pert)

                # E1: fixed s=0, 0B real stream + RGB8
                r_e1, _ = measure_oracle_cached(
                    args, exp, f'p_{loc_i}_{side}_E1', u32_pert,
                    overhead=0, uniform_cache=uniform_cache, fixed_scale=0, keep_bin=False)
                # E2: fixed s=s*(u_base), 2B header, NO scale re-search
                r_e2, _ = measure_oracle_cached(
                    args, exp, f'p_{loc_i}_{side}_E2', u32_pert,
                    overhead=2, uniform_cache=uniform_cache, fixed_scale=s_star_base, keep_bin=False)
                # E3: re-search 2B optimal scale s*(u_pert)
                r_e3, _ = measure_oracle_cached(
                    args, exp, f'p_{loc_i}_{side}_E3', u32_pert,
                    overhead=2, uniform_cache=uniform_cache, fixed_scale=None, keep_bin=False)

                # 验证同一固定 overhead 下 rd_stream_total 差值与 rd_stream_y 差值恒等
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

        # 3) 同 16 坐标子集上的联合动作 Oracle 对照（E0 / E1 / E2 / E3 + 匹配随机对照）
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

        # 匹配随机对照：在完全相同的 16 采样坐标内，按 E0/E3 的 topk8_eta050 多重集随机打乱
        for ref_src in ('E0', 'E3'):
            du_ref = du_cache[(ref_src, 'topk8_eta050')]
            du_rand = matched_random_on_subset(sampled_coords, du_ref, seed=args.seed + 35600 + img_idx * 10 + (0 if ref_src == 'E0' else 1))
            u32_rand = s32.expand8(s35.compose_residual_grid8(u_base, du_rand, clamp_val=0.5))
            n_act = int((du_rand != 0).sum())
            for ov in (0, 2):
                r_r, tr_r = measure_oracle_cached(
                    args, exp, f'rand_match_{ref_src}_topk8_eta050_{ov}', u32_rand,
                    overhead=ov, uniform_cache=uniform_cache, fixed_scale=(0 if ov == 0 else None), keep_bin=False)
                ref_log2 = base_log2_0 if ov == 0 else base_log2_2
                r_r['effective_delta_std_32_vs_upd0'] = float((tr_r['delta'].float().log2() - ref_log2).std(unbiased=False))
                r_r['active_count'] = n_act
                orow[f'rand_match_{ref_src}_topk8_eta050_{ov}'] = r_r

        rec = {
            'img_idx': img_idx,
            'image': item['name'],
            'crop_meta': {k: item['meta'][k] for k in ('name', 'x', 'y', 'crop_seed', 'idx')},
            'sampled_coords': sampled_coords,
            'baselines': {'native': exp.native_row, 'E1_0B': b_e1, 'E2_E3_2B': b_e23},
            'cells': cells,
        }
        per_image_records.append(rec)
        oracle_rows.append(orow)
        s31.save_atomic(exp.out / 'record.json', {'probe_record': rec, 'oracle_row': orow})

        # 打印每图实时摘要
        p03 = _safe_pearson([c['E0_minus'] for c in cells] + [c['E0_plus'] for c in cells],
                            [c['E3_minus'] for c in cells] + [c['E3_plus'] for c in cells])
        print(f"[35E {img_idx+1:2d}/{len(selected_items)}] {item['name']} s*={s_star_base:+d} "
              f"r(E0,E3)={p03:+.3f} | 2B topk8_050: upd0={b_e23['rd_stream_total']:.5f} "
              f"E0={orow['ora_E0_topk8_eta050_2']['rd_stream_total']:.5f} "
              f"E1={orow['ora_E1_topk8_eta050_2']['rd_stream_total']:.5f} "
              f"E2={orow['ora_E2_topk8_eta050_2']['rd_stream_total']:.5f} "
              f"E3={orow['ora_E3_topk8_eta050_2']['rd_stream_total']:.5f} "
              f"randE3={orow['rand_match_E3_topk8_eta050_2']['rd_stream_total']:.5f}",
              flush=True)

        del exp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4) 汇总全量相关性、分项诊断与 Oracle 配对统计
    pair_alignments = {f'{a}_vs_{b}': compute_pair_alignment(per_image_records, a, b) for a, b in PAIR_COMPARISONS}
    comp_diag = compute_component_diagnostics(per_image_records, args)

    labels = ['native', 'upd0_0', 'upd0_2']
    for src in SOURCES:
        for pname, _, _ in ORACLE_POLICIES:
            labels.extend([f'ora_{src}_{pname}_0', f'ora_{src}_{pname}_2'])
    for ref_src in ('E0', 'E3'):
        labels.extend([f'rand_match_{ref_src}_topk8_eta050_0', f'rand_match_{ref_src}_topk8_eta050_2'])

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
                oracle_paired[f'ora_{a}_{pname}_{ov}__ora_{b}_{pname}_{ov}'] = s34.paired_with_rd_total(
                    oracle_rows, f'ora_{a}_{pname}_{ov}', f'ora_{b}_{pname}_{ov}', None)
            for src in SOURCES:
                oracle_paired[f'ora_{src}_{pname}_{ov}__upd0_{ov}'] = s34.paired_with_rd_total(
                    oracle_rows, f'ora_{src}_{pname}_{ov}', f'upd0_{ov}', None)
        for ref_src in ('E0', 'E3'):
            oracle_paired[f'ora_{ref_src}_topk8_eta050_{ov}__rand_match_{ref_src}_topk8_eta050_{ov}'] = s34.paired_with_rd_total(
                oracle_rows, f'ora_{ref_src}_topk8_eta050_{ov}', f'rand_match_{ref_src}_topk8_eta050_{ov}', None)

    summary = {
        'protocol': {
            'n_images': len(selected_items),
            'n_coords_per_image': int(args.n_coords),
            'total_actions_per_source': int(len(selected_items) * args.n_coords * 2),
            'fd_eps': float(args.fd_eps),
            'images': [it['name'] for it in selected_items],
            'sources': list(SOURCES),
            'oracle_policies': [{'name': n, 'top_k': tk, 'eta': eta} for n, tk, eta in ORACLE_POLICIES],
        },
        'pair_alignments': pair_alignments,
        'component_diagnostics': comp_diag,
        'oracle_means': oracle_means,
        'oracle_byte_stats': oracle_byte_stats,
        'oracle_paired': oracle_paired,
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
        parser.error('输出目录已存在（如需覆盖/续跑请加 --resume）')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest',
                'teacher-bank-dir', 'ckpt-antithetic', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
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
    s31.save_atomic(args.output / 'config.json', {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'fingerprints': fingerprints,
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
    })
    run_stage35e(args, prepared, train_items)


if __name__ == '__main__':
    main()
