#!/usr/bin/env python3
"""第 35F 阶段：跨尺度稳健动作价值诊断（7 尺度扫描 + 符号翻转机制检验 + 留一尺度外推 + 真实 0B/2B Oracle 对照）。

核心科学问题：
  Stage 35E 发现单尺度动作价值对全局尺度工作点高度敏感（尺度变化 6 图上 E1↔E2 逐图 Pearson 仅 +0.044）。
  若在离散尺度集合 S_q = {-4, -2, -1, 0, +1, +2, +4}（对数步长 s_q / 256）上独立计算动作价值并取期望：
    1) 微小尺度变化是否真的通过改变潜变量取整翻转集合来改写动作价值？（实测符号翻转 Jaccard 验证）
    2) 跨尺度期望价值在【留一尺度（未参与平均的尺度）】和【实际 2B 工作点 E2】上是否真的比单尺度 E0 更准确？
    3) 在相同 Top-8、η=0.5 决策规则下，跨尺度稳健价值指导的联合动作在真实 0B/2B 完整码流上能否稳定超过 E0、随机对照与 upd0？

预锁定主要对照（运行前确定，杜绝事后挑选）：
- 主对照：Top-8、η=0.5、真实 2B 协议下的 `ora_F3_2`（7 尺度均值）vs `ora_F0_2`（单尺度 E0）、vs `upd0_2`、vs `rand_match_F3_2`；
- 辅助敏感性：`F1`（3 尺度）、`F2`（5 尺度）、`F4`（均值 - 0.5·std，不调 β）、`F_LOSO_sstar`（严格剔除 s* 的均值）、`E2_ref`（已知工作点上界参照），以及 `0B` 协议。

严格约束：
- 零新网络、零重训、零扩大教师库、绝不触碰 20 张开发验证图与 Kodak/CLIC。
- 每个尺度 s_q 独立计算自身基准 J(u_base, s_q)，严禁把所有尺度动作都减去 s=0 的基准。
- 复用按 (exp, scale) 缓存的 uniform 轨迹（首图与无缓存原版做 .bin 比特级断言），支持逐图断点恢复。
"""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import statistics
from unittest.mock import patch

import numpy as np
import torch


def load_sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f'缺少依赖脚本: {filename}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s35e = load_sibling('stage35e', '35e_onedc_rate_constrained_action_value.py')
s35, s34, s33, s32b, s32, s31, free, fit, base = (
    s35e.s35, s35e.s34, s35e.s33, s35e.s32b, s35e.s32, s35e.s31, s35e.free, s35e.fit, s35e.base,
)

SCALES_Q8 = (-4, -2, -1, 0, 1, 2, 4)
SCALES_3 = (-1, 0, 1)
SCALES_5 = (-2, -1, 0, 1, 2)
SCALES_7 = SCALES_Q8
F4_BETA = 0.5
PRIMARY_TOP_K = 8
PRIMARY_ETA = 0.5
ORACLE_METHODS = ('F0', 'F1', 'F2', 'F3', 'F4', 'F_LOSO_sstar', 'E2_ref')


# ------------------------- 1. 任意离散全局尺度下的硬量化代理评估 + 符号翻转捕获 -------------------------

@torch.no_grad()
def eval_hard_objective_at_scale(args, model, metrics, lut, ref, source, grid, scale_q8):
    """在指定离散全局尺度 scale_q8（对数步长 scale_q8/256）下执行真实硬量化前向，并零额外开销捕获整数符号 q。"""
    latent, analysis = source
    codec = model.codec_model
    t = torch.full((1,), model.conditioning_timestep, dtype=torch.long, device=ref.device)
    u32 = s32.expand8(grid)
    alloc = free.Allocation(codec, lut, 'oracle', u32, scale=int(scale_q8))
    captured = {'symbols': None}

    with patch.object(codec, 'training', False), \
         patch.object(codec.enc, 'forward', return_value=analysis), \
         alloc.attach(), model.network_context_manager:
        orig_fwd = codec.forward_four_part_prior

        def spy_fwd(*pargs, **kwargs):
            res = orig_fwd(*pargs, **kwargs)
            if not kwargs.get('write', False):
                captured['symbols'] = res[1].detach().to(torch.int16).cpu()
            return res

        with patch.object(codec, 'forward_four_part_prior', side_effect=spy_fwd):
            x0, enc = model.forward_codec_unet(ref, latent, t, None)

    if captured['symbols'] is None:
        raise RuntimeError('未能从 forward_four_part_prior 捕获硬量化整数符号')
    rgb = free.rgb01(model.vae_decode_image(x0.float()))
    target = free.rgb01(ref)
    lp = float(metrics['lpips'](rgb, target).mean())
    di = float(metrics['dists'](rgb, target).mean())
    rt = float(enc['bpp_hard_y'])
    total = float(args.lpips_weight * lp + args.dists_weight * di + args.rate_weight * rt)
    return {
        'total': total, 'lpips': lp, 'dists': di, 'rate': rt,
        'symbols': captured['symbols'],
    }


def extract_flip_signature(sym_base, sym_pert):
    """返回相对同尺度基准发生取整翻转的潜变量坐标集合及带符号翻转集合（用于跨尺度符号翻转 Jaccard）。"""
    diff = (sym_pert - sym_base).flatten()
    idx = torch.nonzero(diff, as_tuple=False).flatten()
    if idx.numel() == 0:
        return set(), set()
    idx_list = idx.tolist()
    sgn_list = torch.sign(diff[idx]).tolist()
    return set(idx_list), set(zip(idx_list, sgn_list))


def set_jaccard(a, b):
    union = len(a | b)
    if union == 0:
        return 1.0
    return float(len(a & b) / union)


# ------------------------- 2. 跨尺度统计、留一尺度验证与稳健性分类 -------------------------

def _agg_values_from_scale_map(smap, scale_list):
    vals = [float(smap[str(s)]) for s in scale_list]
    mean_v = float(statistics.mean(vals))
    std_v = float(statistics.pstdev(vals)) if len(vals) > 1 else 0.0
    return mean_v, std_v


def attach_aggregated_values_to_cells(cells, s_star_base):
    """在每个采样格上计算 F0/F1/F2/F3/F4、留一尺度均值 LOSO_s 与剔除 s* 的 F_LOSO_sstar。"""
    for c in cells:
        for side in ('minus', 'plus'):
            smap = c['by_scale'][side]
            v0 = float(smap['0'])
            m3, _ = _agg_values_from_scale_map(smap, SCALES_3)
            m5, _ = _agg_values_from_scale_map(smap, SCALES_5)
            m7, std7 = _agg_values_from_scale_map(smap, SCALES_7)
            c[f'F0_{side}'] = v0
            c[f'F1_{side}'] = m3
            c[f'F2_{side}'] = m5
            c[f'F3_{side}'] = m7
            c[f'F3_std_{side}'] = std7
            c[f'F4_{side}'] = float(m7 - F4_BETA * std7)

            # 每个尺度的留一均值（严格剔除该尺度自身）
            for s in SCALES_7:
                others = [x for x in SCALES_7 if x != s]
                m_lo, _ = _agg_values_from_scale_map(smap, others)
                c[f'S{s}_{side}'] = float(smap[str(s)])
                c[f'LOSO_S{s}_{side}'] = m_lo

            # 严格剔除该图实际 2B 工作点 s*(u_base) 的跨尺度均值（若 s* 在 S_q 内则剔除）
            excl_sstar = [x for x in SCALES_7 if x != int(s_star_base)]
            m_ex, _ = _agg_values_from_scale_map(smap, excl_sstar)
            c[f'F_LOSO_sstar_{side}'] = m_ex


def compute_cross_scale_diagnostics(per_image_records):
    """汇总 7×7 尺度相关矩阵、留一尺度泛化、符号翻转机制与动作稳健性分类。"""
    # 1) 7×7 跨尺度相关矩阵（含与 s=0 的完整对比及所有相邻尺度对比）
    scale_matrix = {}
    for i, sa in enumerate(SCALES_7):
        for sb in SCALES_7[i + 1:]:
            scale_matrix[f'S{sa}_vs_S{sb}'] = s35e.compute_pair_alignment(per_image_records, f'S{sa}', f'S{sb}')

    # 2) 留一尺度验证（LOSO）：在未参与平均的尺度 s_held 上，比较 LOSO_mean6 vs 单尺度 s=0 vs 最近邻单尺度
    loso = {}
    for idx_s, s_held in enumerate(SCALES_7):
        nearest = SCALES_7[idx_s - 1] if idx_s > 0 else SCALES_7[1]
        entry = {
            'LOSO_mean6_vs_held': s35e.compute_pair_alignment(per_image_records, f'LOSO_S{s_held}', f'S{s_held}'),
            'nearest_single_scale': int(nearest),
            'nearest_single_vs_held': s35e.compute_pair_alignment(per_image_records, f'S{nearest}', f'S{s_held}'),
        }
        if s_held != 0:
            entry['F0_s0_vs_held'] = s35e.compute_pair_alignment(per_image_records, 'S0', f'S{s_held}')
        loso[f'held_S{s_held}'] = entry

    # 跨全部 6 个非零留出尺度的汇总均值（LOSO_mean6 vs F0_s0）
    loso_nonzero_summary = {}
    for metric in ('action_pearson_pooled', 'action_spearman_pooled', 'pos_neg_sign_agreement',
                   'best_action_3way_agreement', 'direction_2way_agreement_nontied', 'topk_overlap_k4', 'topk_overlap_k8'):
        m_lo = [loso[f'held_S{s}']['LOSO_mean6_vs_held'][metric] for s in SCALES_7 if s != 0]
        m_f0 = [loso[f'held_S{s}']['F0_s0_vs_held'][metric] for s in SCALES_7 if s != 0]
        m_nn = [loso[f'held_S{s}']['nearest_single_vs_held'][metric] for s in SCALES_7 if s != 0]
        loso_nonzero_summary[metric] = {
            'LOSO_mean6_avg': float(statistics.mean(m_lo)),
            'F0_s0_avg': float(statistics.mean(m_f0)),
            'nearest_single_avg': float(statistics.mean(m_nn)),
            'delta_LOSO_minus_F0': float(statistics.mean(m_lo) - statistics.mean(m_f0)),
        }

    # 3) 对真实 2B 工作点 E2 的预测对齐（全 8 图 + 排除 s*=0 的尺度变化子集）
    changed_recs = [r for r in per_image_records if int(r['s_star_base']) != 0]
    vs_e2 = {
        'all_images': {
            m: s35e.compute_pair_alignment(per_image_records, m, 'E2_ref')
            for m in ('F0', 'F1', 'F2', 'F3', 'F4', 'F_LOSO_sstar')
        },
        'scale_changed_only': (
            {
                m: s35e.compute_pair_alignment(changed_recs, m, 'E2_ref')
                for m in ('F0', 'F1', 'F2', 'F3', 'F4', 'F_LOSO_sstar')
            } if changed_recs else None
        ),
        'n_scale_changed_images': len(changed_recs),
    }

    # 4) 实际符号翻转机制统计（按尺度统计翻转数、相对 s=0 的翻转 Jaccard 与带符号 Jaccard、与价值一致性相关性）
    flip_by_scale = {}
    jacc_all, val_abs_diff_all, sign_same_all = [], [], []
    for s in SCALES_7:
        n_flips, j_u, j_s = [], [], []
        for rec in per_image_records:
            for c in rec['cells']:
                for side in ('minus', 'plus'):
                    n_flips.append(int(c['flip_stats'][side]['n_flips'][str(s)]))
                    if s != 0:
                        ju = float(c['flip_stats'][side]['jaccard_vs_s0'][str(s)])
                        js = float(c['flip_stats'][side]['signed_jaccard_vs_s0'][str(s)])
                        j_u.append(ju)
                        j_s.append(js)
                        v0 = float(c['by_scale'][side]['0'])
                        vs = float(c['by_scale'][side][str(s)])
                        jacc_all.append(js)
                        val_abs_diff_all.append(abs(vs - v0))
                        sign_same_all.append(1.0 if ((vs > 0) == (v0 > 0)) else 0.0)
        flip_by_scale[f'S{s}'] = {
            'mean_n_flips': float(statistics.mean(n_flips)) if n_flips else 0.0,
            'mean_jaccard_vs_s0': float(statistics.mean(j_u)) if j_u else 1.0,
            'mean_signed_jaccard_vs_s0': float(statistics.mean(j_s)) if j_s else 1.0,
        }
    r_j_diff, _ = s35e._safe_pearson_flag(jacc_all, val_abs_diff_all)
    r_j_sign, _ = s35e._safe_pearson_flag(jacc_all, sign_same_all)
    flip_mechanism = {
        'by_scale': flip_by_scale,
        'corr_signed_flip_jaccard_vs_abs_value_diff': r_j_diff,
        'corr_signed_flip_jaccard_vs_sign_agreement': r_j_sign,
    }

    # 5) 动作跨尺度稳定性分类统计（所有 256 个动作）
    all_means, all_stds, pos_counts = [], [], []
    for rec in per_image_records:
        for c in rec['cells']:
            for side in ('minus', 'plus'):
                m7 = float(c[f'F3_{side}'])
                sd7 = float(c[f'F3_std_{side}'])
                n_pos = sum(1 for s in SCALES_7 if float(c['by_scale'][side][str(s)]) > 0.0)
                all_means.append(m7)
                all_stds.append(sd7)
                pos_counts.append(n_pos)
    med_std = float(statistics.median(all_stds)) if all_stds else 0.0
    # 稳定有利：mean > 0 且 std <= med_std（同时统计 >=5/7 尺度为正的比例）
    stability_taxonomy = {
        'n_actions': len(all_means),
        'mean7_abs_avg': float(statistics.mean(abs(x) for x in all_means)) if all_means else 0.0,
        'std7_avg': float(statistics.mean(all_stds)) if all_stds else 0.0,
        'std7_median': med_std,
        'mean_abs_snr_ratio': float(statistics.mean(abs(m) / max(sd, 1e-12) for m, sd in zip(all_means, all_stds))) if all_means else 0.0,
        'frac_pos_in_all_7_scales': float(sum(1 for k in pos_counts if k == 7) / len(pos_counts)) if pos_counts else 0.0,
        'frac_pos_in_ge5_scales': float(sum(1 for k in pos_counts if k >= 5) / len(pos_counts)) if pos_counts else 0.0,
        'frac_neg_in_all_7_scales': float(sum(1 for k in pos_counts if k == 0) / len(pos_counts)) if pos_counts else 0.0,
        'counts_by_quadrant': {
            'stable_pos_mean_gt0_std_le_med': sum(1 for m, sd in zip(all_means, all_stds) if m > 0 and sd <= med_std),
            'phase_sensitive_pos_mean_gt0_std_gt_med': sum(1 for m, sd in zip(all_means, all_stds) if m > 0 and sd > med_std),
            'stable_nonpos_mean_le0_std_le_med': sum(1 for m, sd in zip(all_means, all_stds) if m <= 0 and sd <= med_std),
            'volatile_nonpos_mean_le0_std_gt_med': sum(1 for m, sd in zip(all_means, all_stds) if m <= 0 and sd > med_std),
        },
    }

    return {
        'scale_matrix': scale_matrix,
        'leave_one_scale_out': loso,
        'loso_nonzero_summary': loso_nonzero_summary,
        'alignment_vs_real_E2': vs_e2,
        'symbol_flip_mechanism': flip_mechanism,
        'stability_taxonomy': stability_taxonomy,
    }


@torch.no_grad()
def evaluate_frozen_predictors_vs_cross_scale(args, prepared, selected_items, per_image_records):
    """零重训训练域诊断：比较冻结 M1/M3（3 种子）对单尺度 F0 与跨尺度均值 F1/F2/F3/F4 的一致性。"""
    if not args.stage35c_ckpt_dir or not args.stage35c_ckpt_dir.is_dir():
        return None
    _, _, device, _, _, _ = prepared
    out = {'note': 'in_train_domain_alignment_diagnostic_NOT_generalization', 'methods': {}}
    for m in ('M1', 'M3'):
        nets = []
        for s_idx in range(args.num_seeds):
            ckpt = args.stage35c_ckpt_dir / f'{m}_s{s_idx}.safetensors'
            if not ckpt.is_file():
                raise FileNotFoundError(f'缺少冻结权重: {ckpt}')
            nets.append(s35.reload_deployment(ckpt, device).requires_grad_(False).eval().delta_net)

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
            f'pred_{m}_vs_{tgt}': s35e.compute_pair_alignment(aug_recs, f'pred_{m}', tgt)
            for tgt in ('F0', 'F1', 'F2', 'F3', 'F4', 'E2_ref')
        }
    return out


# ------------------------- 3. 主实验流程 -------------------------

def run_stage35f(args, prepared, train_items):
    _, model, device, metrics, lut, _ = prepared
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    # 可选加载 Stage 35E 的 actions_raw.json 用于复用严格一致的 E2_ref（若坐标不匹配则实时现算）
    e2_lookup = {}
    if args.stage35e_raw and args.stage35e_raw.is_file():
        raw35e = json.loads(args.stage35e_raw.read_text())
        for r35e in raw35e.get('per_image_records', []):
            e2_lookup[r35e['image']] = r35e

    selected_items = train_items[:args.n_images]
    seen = set()
    per_image_records = []
    oracle_rows = []
    checks_passed = False

    for img_idx, item in enumerate(selected_items):
        exp_dir = out_dir / f'img_{img_idx:02d}_{Path(item["name"]).stem}'
        rng = torch.Generator().manual_seed(args.seed + 35500 + img_idx)
        flat_indices = sorted(torch.randperm(64, generator=rng)[:args.n_coords].tolist())
        sampled_coords = [[int(r), int(c)] for r, c in (divmod(int(fi), 8) for fi in flat_indices)]

        rec_path = exp_dir / 'record.json'
        if args.resume and rec_path.is_file():
            cached = json.loads(rec_path.read_text())
            pr = cached.get('probe_record', {})
            orow = cached.get('oracle_row', {})
            if (pr.get('image') == item['name']
                    and pr.get('sampled_coords') == sampled_coords
                    and len(pr.get('cells', [])) == args.n_coords):
                per_image_records.append(pr)
                oracle_rows.append(orow)
                print(f'[35F-Resume {img_idx+1:2d}/{len(selected_items)}] 复用已落盘 {item["name"]}', flush=True)
                continue

        if exp_dir.exists():
            shutil.rmtree(exp_dir)
        exp = s35.crop_experiment(sub_args, prepared, item, exp_dir, seen)
        u_base = item['base_grid'].to(device).float()
        u32_base = s32.expand8(u_base)
        uniform_cache = {}

        # 1) 真实 0B 与 2B 基准（获得 s*(u_base)）
        b_0, tr_b0 = s35e.measure_oracle_cached(
            args, exp, 'base_0B', u32_base, overhead=0, uniform_cache=uniform_cache, fixed_scale=0, keep_bin=(img_idx == 0))
        b_2, tr_b2 = s35e.measure_oracle_cached(
            args, exp, 'base_2B', u32_base, overhead=2, uniform_cache=uniform_cache, fixed_scale=None, keep_bin=(img_idx == 0))
        s_star_base = int(b_2['scale_q8'])
        base_log2_0 = tr_b0['delta'].float().log2()
        base_log2_2 = tr_b2['delta'].float().log2()

        # 2) 在 7 个离散尺度上各自独立计算基础 RD 与基础符号（严禁跨尺度混用 s=0 基准）
        scale_baselines = {}
        for sq in SCALES_7:
            scale_baselines[sq] = eval_hard_objective_at_scale(args, model, metrics, lut, exp.ref, exp.source, u_base, sq)

        # 首图强断言：s=0 必须严格复现 s32.eval_real_hard_objective 与缓存 E0；uniform 缓存必须与无缓存 .bin 比特一致
        if img_idx == 0:
            ev0_ref = s32.eval_real_hard_objective(args, model, metrics, lut, exp.ref, exp.source, u_base)
            assert abs(ev0_ref['total'] - scale_baselines[0]['total']) < 1e-10, 's=0 基础评估与 Stage 32 不一致！'
            ref_b0, tr_r0 = s33.measure_compact_with_trace(args, exp, 'ref_uncached_0B', 'oracle', u32_base, 0)
            ref_b2, tr_r2 = s33.measure_compact_with_trace(args, exp, 'ref_uncached_2B', 'oracle', u32_base, 2)
            assert (exp.out / 'ref_uncached_0B.bin').read_bytes() == (exp.out / 'base_0B.bin').read_bytes()
            assert (exp.out / 'ref_uncached_2B.bin').read_bytes() == (exp.out / 'base_2B.bin').read_bytes()
            s33.assert_oracle_hz_equivalence(ref_b0, tr_r0, b_0, tr_b0, '35F:cache_0B')
            s33.assert_oracle_hz_equivalence(ref_b2, tr_r2, b_2, tr_b2, '35F:cache_2B')
            for fn in ('base_0B.bin', 'base_2B.bin', 'ref_uncached_0B.bin', 'ref_uncached_2B.bin'):
                (exp.out / fn).unlink(missing_ok=True)
            checks_passed = True

        # 检查是否可直接复用 Stage 35E 严格一致的 E2_ref（否则现场测量 E2_ref）
        reuse_e2 = None
        cand35e = e2_lookup.get(item['name'])
        if (cand35e is not None
                and cand35e.get('sampled_coords') == sampled_coords
                and int(cand35e['baselines']['E2_E3_2B']['scale_q8']) == s_star_base):
            reuse_e2 = cand35e['cells']

        # 3) 逐采样坐标、逐尺度测量动作价值与实际潜变量符号翻转集合
        cells = []
        max_e0_diff = 0.0
        for loc_i, (r, c) in enumerate(sampled_coords):
            cell = {
                'local_idx': loc_i, 'flat_idx': int(r * 8 + c), 'r': int(r), 'c': int(c),
                'E0_cache_minus': float(item['v_minus'][0, 0, r, c]),
                'E0_cache_plus': float(item['v_plus'][0, 0, r, c]),
                'by_scale': {'minus': {}, 'plus': {}},
                'by_scale_comp': {'minus': {}, 'plus': {}},
                'flip_stats': {
                    'minus': {'n_flips': {}, 'jaccard_vs_s0': {}, 'signed_jaccard_vs_s0': {}},
                    'plus': {'n_flips': {}, 'jaccard_vs_s0': {}, 'signed_jaccard_vs_s0': {}},
                },
            }
            for side, sign in (('minus', -1.0), ('plus', +1.0)):
                g_pert = u_base.clone()
                g_pert[0, 0, r, c] += sign * args.fd_eps
                flips_u = {}
                flips_s = {}
                for sq in SCALES_7:
                    sb = scale_baselines[sq]
                    ev = eval_hard_objective_at_scale(args, model, metrics, lut, exp.ref, exp.source, g_pert, sq)
                    val_rd = float(sb['total'] - ev['total'])
                    cell['by_scale'][side][str(sq)] = val_rd
                    cell['by_scale_comp'][side][str(sq)] = {
                        'd_lpips': float(ev['lpips'] - sb['lpips']),
                        'd_dists': float(ev['dists'] - sb['dists']),
                        'd_rate': float(ev['rate'] - sb['rate']),
                    }
                    fu, fs = extract_flip_signature(sb['symbols'], ev['symbols'])
                    flips_u[sq] = fu
                    flips_s[sq] = fs
                    cell['flip_stats'][side]['n_flips'][str(sq)] = len(fu)
                for sq in SCALES_7:
                    cell['flip_stats'][side]['jaccard_vs_s0'][str(sq)] = set_jaccard(flips_u[0], flips_u[sq])
                    cell['flip_stats'][side]['signed_jaccard_vs_s0'][str(sq)] = set_jaccard(flips_s[0], flips_s[sq])

                e0_live = cell['by_scale'][side]['0']
                e0_cache = cell[f'E0_cache_{side}']
                max_e0_diff = max(max_e0_diff, abs(e0_live - e0_cache))

                # 获取已知工作点 E2_ref（优先复用严格同坐标 35E 数据，否则现算真实固定尺度 s_star_base）
                if reuse_e2 is not None:
                    cell[f'E2_ref_{side}'] = float(reuse_e2[loc_i][f'E2_{side}'])
                else:
                    r_e2, _ = s35e.measure_oracle_cached(
                        args, exp, f'e2_{loc_i}_{side}', s32.expand8(g_pert),
                        overhead=2, uniform_cache=uniform_cache, fixed_scale=s_star_base, keep_bin=False)
                    cell[f'E2_ref_{side}'] = float(b_2['rd_stream_total'] - r_e2['rd_stream_total'])
            cells.append(cell)

        if max_e0_diff > 1e-5:
            raise RuntimeError(f'{item["name"]}: s=0 动作价值与缓存 E0 最大误差过大: {max_e0_diff:.3e}')
        if img_idx == 0:
            print(f'[35F-Check] cache .bin bit-exact & all {args.n_coords*2} s=0 actions match E0 (max_diff={max_e0_diff:.2e}) '
                  f'& E2_reused={reuse_e2 is not None} PASSED!', flush=True)

        attach_aggregated_values_to_cells(cells, s_star_base)

        # 4) 联合动作 Oracle 真实 0B/2B 码流验收（全部统一 Top-8, η=0.5）
        orow = {
            'image': item['name'],
            'native': exp.native_row,
            'upd0_0': {**b_0, 'effective_delta_std_32_vs_upd0': 0.0, 'active_count': 0},
            'upd0_2': {**b_2, 'effective_delta_std_32_vs_upd0': 0.0, 'active_count': 0},
        }
        du_cache = {}
        for m in ORACLE_METHODS:
            vm_vec = [c[f'{m}_minus'] for c in cells]
            vp_vec = [c[f'{m}_plus'] for c in cells]
            du = s35e.build_subset_oracle_delta_u(
                sampled_coords, vm_vec, vp_vec, eps=args.fd_eps, eta=PRIMARY_ETA, top_k=PRIMARY_TOP_K, device=device)
            du_cache[m] = du
            u32_joint = s32.expand8(s35.compose_residual_grid8(u_base, du, clamp_val=0.5))
            n_act = int((du != 0).sum())
            for ov in (0, 2):
                r_j, tr_j = s35e.measure_oracle_cached(
                    args, exp, f'ora_{m}_{ov}', u32_joint,
                    overhead=ov, uniform_cache=uniform_cache, fixed_scale=(0 if ov == 0 else None), keep_bin=False)
                ref_log2 = base_log2_0 if ov == 0 else base_log2_2
                r_j['effective_delta_std_32_vs_upd0'] = float((tr_j['delta'].float().log2() - ref_log2).std(unbiased=False))
                r_j['active_count'] = n_act
                orow[f'ora_{m}_{ov}'] = r_j

        # 同 16 坐标子集上的匹配随机对照（匹配 F0 与 F3）
        for ref_m, sd_off in (('F0', 0), ('F3', 1)):
            du_rand = s35e.matched_random_on_subset(sampled_coords, du_cache[ref_m], seed=args.seed + 35700 + img_idx * 10 + sd_off)
            u32_rand = s32.expand8(s35.compose_residual_grid8(u_base, du_rand, clamp_val=0.5))
            n_act = int((du_rand != 0).sum())
            for ov in (0, 2):
                r_r, tr_r = s35e.measure_oracle_cached(
                    args, exp, f'rand_match_{ref_m}_{ov}', u32_rand,
                    overhead=ov, uniform_cache=uniform_cache, fixed_scale=(0 if ov == 0 else None), keep_bin=False)
                ref_log2 = base_log2_0 if ov == 0 else base_log2_2
                r_r['effective_delta_std_32_vs_upd0'] = float((tr_r['delta'].float().log2() - ref_log2).std(unbiased=False))
                r_r['active_count'] = n_act
                orow[f'rand_match_{ref_m}_{ov}'] = r_r

        rec = {
            'img_idx': img_idx,
            'image': item['name'],
            's_star_base': s_star_base,
            'e2_reused_from_35e': reuse_e2 is not None,
            'crop_meta': {k: item['meta'][k] for k in ('name', 'x', 'y', 'crop_seed', 'idx')},
            'sampled_coords': sampled_coords,
            'scale_baselines': {str(sq): {k: v for k, v in sb.items() if k != 'symbols'} for sq, sb in scale_baselines.items()},
            'stream_baselines': {'native': exp.native_row, 'upd0_0': b_0, 'upd0_2': b_2},
            'cells': cells,
        }
        per_image_records.append(rec)
        oracle_rows.append(orow)
        s31.save_atomic(rec_path, {'probe_record': rec, 'oracle_row': orow})

        print(f"[35F {img_idx+1:2d}/{len(selected_items)}] {item['name']} s*={s_star_base:+d} | 2B: "
              f"upd0={b_2['rd_stream_total']:.5f} F0={orow['ora_F0_2']['rd_stream_total']:.5f} "
              f"F1={orow['ora_F1_2']['rd_stream_total']:.5f} F2={orow['ora_F2_2']['rd_stream_total']:.5f} "
              f"F3={orow['ora_F3_2']['rd_stream_total']:.5f} F4={orow['ora_F4_2']['rd_stream_total']:.5f} "
              f"LOSO={orow['ora_F_LOSO_sstar_2']['rd_stream_total']:.5f} E2={orow['ora_E2_ref_2']['rd_stream_total']:.5f}",
              flush=True)

        del exp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5) 汇总全套跨尺度诊断、真实码流 Oracle 配对 CI 与冻结 M1/M3 对齐
    cross_scale_diag = compute_cross_scale_diagnostics(per_image_records)

    labels = ['native', 'upd0_0', 'upd0_2']
    for m in ORACLE_METHODS:
        labels.extend([f'ora_{m}_0', f'ora_{m}_2'])
    for ref_m in ('F0', 'F3'):
        labels.extend([f'rand_match_{ref_m}_0', f'rand_match_{ref_m}_2'])

    oracle_means = {}
    for lbl in labels:
        mm = s33.average_metric_rows([r[lbl] for r in oracle_rows])
        if all('effective_delta_std_32_vs_upd0' in r[lbl] for r in oracle_rows):
            mm['effective_delta_std_32_vs_upd0'] = float(statistics.mean(r[lbl]['effective_delta_std_32_vs_upd0'] for r in oracle_rows))
            mm['active_count_mean'] = float(statistics.mean(r[lbl]['active_count'] for r in oracle_rows))
        oracle_means[lbl] = mm
    oracle_byte_stats = {lbl: s33.byte_error_summary(oracle_rows, lbl, args.byte_tolerance) for lbl in labels if lbl != 'native'}

    oracle_paired = {}
    for ov in ('0', '2'):
        for m in ('F1', 'F2', 'F3', 'F4', 'F_LOSO_sstar', 'E2_ref'):
            ka, kb = f'ora_{m}_{ov}', f'ora_F0_{ov}'
            p = s34.paired_with_rd_total(oracle_rows, ka, kb, None)
            p['delta_active_count_mean'] = float(oracle_means[ka]['active_count_mean'] - oracle_means[kb]['active_count_mean'])
            p['delta_eff_std32_mean'] = float(oracle_means[ka]['effective_delta_std_32_vs_upd0'] - oracle_means[kb]['effective_delta_std_32_vs_upd0'])
            oracle_paired[f'{ka}__{kb}'] = p
        for m in ORACLE_METHODS:
            ka, kb = f'ora_{m}_{ov}', f'upd0_{ov}'
            oracle_paired[f'{ka}__{kb}'] = s34.paired_with_rd_total(oracle_rows, ka, kb, None)
        for ref_m in ('F0', 'F3'):
            ka, kb = f'ora_{ref_m}_{ov}', f'rand_match_{ref_m}_{ov}'
            oracle_paired[f'{ka}__{kb}'] = s34.paired_with_rd_total(oracle_rows, ka, kb, None)
        oracle_paired[f'ora_F3_{ov}__ora_E2_ref_{ov}'] = s34.paired_with_rd_total(oracle_rows, f'ora_F3_{ov}', f'ora_E2_ref_{ov}', None)

    pred_align = evaluate_frozen_predictors_vs_cross_scale(args, prepared, selected_items, per_image_records)

    summary = {
        'protocol': {
            'n_images': len(selected_items),
            'n_coords_per_image': int(args.n_coords),
            'scales_q8': list(SCALES_7),
            'fd_eps': float(args.fd_eps),
            'oracle_top_k': PRIMARY_TOP_K,
            'oracle_eta': PRIMARY_ETA,
            'f4_beta': F4_BETA,
            'primary_oracle_comparison': {
                'method': 'F3 (7-scale mean)',
                'overhead': 2,
                'key_F3_vs_F0': 'ora_F3_2__ora_F0_2',
                'key_F3_vs_upd0': 'ora_F3_2__upd0_2',
                'key_F3_vs_rand': 'ora_F3_2__rand_match_F3_2',
            },
            'images': [it['name'] for it in selected_items],
            'checks_passed': bool(checks_passed),
        },
        'cross_scale_diagnostics': cross_scale_diag,
        'oracle_means': oracle_means,
        'oracle_byte_stats': oracle_byte_stats,
        'oracle_paired': oracle_paired,
        'frozen_predictor_alignment_train_domain': pred_align,
    }
    s31.save_atomic(out_dir / 'scales_raw.json', {'per_image_records': per_image_records, 'oracle_rows': oracle_rows})
    s31.save_atomic(out_dir / 'summary.json', summary)
    print('[35F LOSO NONZERO SUMMARY]', json.dumps(cross_scale_diag['loso_nonzero_summary'], indent=2), flush=True)
    print('STAGE 35F COMPLETE', flush=True)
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
    parser.add_argument('--stage35e-raw', type=Path, help='可选：复用 Stage 35E actions_raw.json 中严格同坐标的 E2 参照')
    parser.add_argument('--stage35c-ckpt-dir', type=Path, help='可选：冻结 Stage 35C M1/M3 权重用于训练域一致性诊断')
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
        'scales_q8': list(SCALES_7),
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
    }
    if args.resume and cfg_path.is_file():
        old_cfg = json.loads(cfg_path.read_text())
        for key in ('fingerprints', 'n_images', 'n_coords', 'fd_eps', 'seed', 'scales_q8'):
            if old_cfg.get(key) != new_cfg.get(key):
                raise RuntimeError(f'--resume 配置校验失败 ({key} 不一致)，拒绝混用旧断点目录！')
    else:
        s31.save_atomic(cfg_path, new_cfg)

    run_stage35f(args, prepared, train_items)


if __name__ == '__main__':
    main()
