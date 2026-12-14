#!/usr/bin/env python3
"""第 35G 阶段：宏观量化动作价值可行性诊断（ε = 0.03 vs 0.15 vs 0.25，跨尺度稳定性 + 真实 0B/2B Oracle 对照）。

核心研究问题（空间动作价值主线的最后一次可行性验证）：
  35E/35F 表明微小动作 ε=0.03（步长约 ±2%）受单尺度取整边界强烈支配，跨尺度稳定性极弱。
  若将动作幅度扩大至宏观区域比特重分配尺度（主实验 ε=0.15，步长约 -9.9%/+11.0%；辅助 ε=0.25，约 -15.9%/+18.9%）：
    1) 跨尺度价值一致性（s ∈ {-1, 0, +1, s*}）与潜变量翻转集合稳定性是否明显改善？
    2) 在标签测量与执行幅度严格一致（η=1.0，Top-8 正收益门控）下，宏观动作 Oracle 在真实 2B 完整码流 RD 上
       能否稳定优于 upd0、微动作 ε=0.03 与严格匹配的随机扰动？
    3) 宏观动作是否会破坏冻结 OneDC 解码器原本的潜变量分布，导致感知画质退化？

预锁定主要对照（运行前确定，杜绝事后挑选）：
- 主宏观幅度：ε = 0.15，η = 1.0，Top-8，真实 2B 协议：
  - 尺度无关主对照：`ora_e015_s0_eta100_2` vs `upd0_2` / `ora_e003_s0_eta100_2` / `rand_e015_s0_eta100_2`；
  - 尺度条件化参照：`ora_e015_sstar_eta100_2` vs `upd0_2` / `ora_e003_sstar_eta100_2` / `rand_e015_sstar_eta100_2`；
- 辅助敏感性：`m3`（{-1,0,+1} 3 尺度均值）、ε = 0.25、历史 `ε = 0.03, η = 0.5` 及 `0B` 协议。

严格约束：
- 零新网络、零重训、零扩大教师库、绝不触碰 20 张开发验证图与 Kodak/CLIC。
- 复用原 8 张训练图与原 16 个固定采样坐标，每个尺度使用独立基础 RD，支持逐图断点恢复。
"""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import statistics

import torch


def load_sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f'缺少依赖脚本: {filename}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s35f = load_sibling('stage35f', '35f_onedc_cross_scale_action_value.py')
s35e = s35f.s35e
s35, s34, s33, s32b, s32, s31, free, fit, base = (
    s35e.s35, s35e.s34, s35e.s33, s35e.s32b, s35e.s32, s35e.s31, s35e.free, s35e.fit, s35e.base,
)

EPS_LIST = (0.03, 0.15, 0.25)
EPS_TAGS = {0.03: 'e003', 0.15: 'e015', 0.25: 'e025'}
BASE_SCALES = (-1, 0, 1)
PRIMARY_TOP_K = 8


# ------------------------- 1. 跨幅度 × 跨尺度诊断汇总 -------------------------

def compute_eps_diagnostics(per_image_records, eps_tag):
    """汇总单个动作幅度 eps_tag 在 {-1, 0, +1, s*} 上的跨尺度一致性、符号翻转稳定性与裁剪路径审计。"""
    changed_recs = [r for r in per_image_records if int(r['s_star_base']) != 0]

    # 1) 跨尺度对齐矩阵（all_images + scale_changed_only）
    align = {
        'S-1_vs_S0': s35e.compute_pair_alignment(per_image_records, f'{eps_tag}_S-1', f'{eps_tag}_S0'),
        'S0_vs_S1': s35e.compute_pair_alignment(per_image_records, f'{eps_tag}_S0', f'{eps_tag}_S1'),
        'S-1_vs_S1': s35e.compute_pair_alignment(per_image_records, f'{eps_tag}_S-1', f'{eps_tag}_S1'),
        'S0_vs_sstar_all': s35e.compute_pair_alignment(per_image_records, f'{eps_tag}_S0', f'{eps_tag}_sstar'),
        'm3_vs_sstar_all': s35e.compute_pair_alignment(per_image_records, f'{eps_tag}_m3', f'{eps_tag}_sstar'),
        'S0_vs_sstar_changed': (
            s35e.compute_pair_alignment(changed_recs, f'{eps_tag}_S0', f'{eps_tag}_sstar') if changed_recs else None
        ),
        'm3_vs_sstar_changed': (
            s35e.compute_pair_alignment(changed_recs, f'{eps_tag}_m3', f'{eps_tag}_sstar') if changed_recs else None
        ),
        'n_scale_changed_images': len(changed_recs),
    }

    # 2) 3 尺度稳定性（{-1, 0, +1}）与符号翻转统计
    means3, stds3, pos_counts = [], [], []
    flips_by_k = {k: [] for k in ('S-1', 'S0', 'S1', 'sstar')}
    jacc_by_k = {k: [] for k in ('S-1', 'S1', 'sstar', 'sstar_changed')}
    sjacc_by_k = {k: [] for k in ('S-1', 'S1', 'sstar', 'sstar_changed')}
    pert_clamps, max_u32_diffs = [], []
    max_abs_g = 0.0

    for rec in per_image_records:
        s_changed = int(rec['s_star_base']) != 0
        tc = rec['transform_checks'][eps_tag]
        pert_clamps.append(float(tc['pert_triggers_clamp_frac']))
        max_u32_diffs.append(float(tc['max_abs_u32_diff_probe_vs_compose']))
        max_abs_g = max(max_abs_g, float(tc['max_abs_g_pert']))

        for c in rec['cells']:
            for side in ('minus', 'plus'):
                vals3 = [float(c[f'{eps_tag}_S{sq}_{side}']) for sq in BASE_SCALES]
                m3 = float(statistics.mean(vals3))
                sd3 = float(statistics.pstdev(vals3))
                means3.append(m3)
                stds3.append(sd3)
                pos_counts.append(sum(1 for v in vals3 if v > 0.0))

                fs = c['flip_stats'][eps_tag][side]
                for k in ('S-1', 'S0', 'S1', 'sstar'):
                    flips_by_k[k].append(int(fs['n_flips'][k]))
                for k in ('S-1', 'S1', 'sstar'):
                    jacc_by_k[k].append(float(fs['jaccard_vs_s0'][k]))
                    sjacc_by_k[k].append(float(fs['signed_jaccard_vs_s0'][k]))
                if s_changed:
                    jacc_by_k['sstar_changed'].append(float(fs['jaccard_vs_s0']['sstar']))
                    sjacc_by_k['sstar_changed'].append(float(fs['signed_jaccard_vs_s0']['sstar']))

    n_act = len(means3)
    return {
        'alignment': align,
        'stability_3scales': {
            'n_actions': n_act,
            'mean3_abs_avg': float(statistics.mean(abs(x) for x in means3)) if n_act else 0.0,
            'std3_avg': float(statistics.mean(stds3)) if n_act else 0.0,
            'mean_abs_snr_ratio': float(statistics.mean(abs(m) / max(sd, 1e-12) for m, sd in zip(means3, stds3))) if n_act else 0.0,
            'frac_pos_all_3': float(sum(1 for k in pos_counts if k == 3) / n_act) if n_act else 0.0,
            'frac_neg_all_3': float(sum(1 for k in pos_counts if k == 0) / n_act) if n_act else 0.0,
            'frac_consistent_sign_all_3': float(sum(1 for k in pos_counts if k in (0, 3)) / n_act) if n_act else 0.0,
        },
        'symbol_flips': {
            'mean_n_flips': {k: float(statistics.mean(v)) if v else 0.0 for k, v in flips_by_k.items()},
            'mean_jaccard_vs_s0': {k: float(statistics.mean(v)) if v else 0.0 for k, v in jacc_by_k.items()},
            'mean_signed_jaccard_vs_s0': {k: float(statistics.mean(v)) if v else 0.0 for k, v in sjacc_by_k.items()},
        },
        'transform_path_check': {
            'pert_triggers_clamp_frac_mean': float(statistics.mean(pert_clamps)) if pert_clamps else 0.0,
            'max_abs_g_pert': float(max_abs_g),
            'max_abs_u32_diff_probe_vs_compose': float(max(max_u32_diffs)) if max_u32_diffs else 0.0,
        },
    }


# ------------------------- 2. 主实验流程 -------------------------

def run_stage35g(args, prepared, train_items):
    _, model, device, metrics, lut, _ = prepared
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    selected_items = train_items[:args.n_images]
    seen = set()
    per_image_records = []
    oracle_rows = []
    checks_passed = False

    # 定义所有联合 Oracle 配置：(name, eps, source_key, eta, make_rand)
    oracle_specs = [
        # 预锁定主实验 + 三幅度 η=1.0 统一对照
        ('e003_s0_eta100', 0.03, 'e003_S0', 1.0, True),
        ('e003_m3_eta100', 0.03, 'e003_m3', 1.0, False),
        ('e003_sstar_eta100', 0.03, 'e003_sstar', 1.0, True),
        ('e015_s0_eta100', 0.15, 'e015_S0', 1.0, True),
        ('e015_m3_eta100', 0.15, 'e015_m3', 1.0, False),
        ('e015_sstar_eta100', 0.15, 'e015_sstar', 1.0, True),
        ('e025_s0_eta100', 0.25, 'e025_S0', 1.0, True),
        ('e025_m3_eta100', 0.25, 'e025_m3', 1.0, False),
        ('e025_sstar_eta100', 0.25, 'e025_sstar', 1.0, True),
        # 历史 η=0.5 对照（ε=0.03）
        ('e003_s0_eta050', 0.03, 'e003_S0', 0.5, False),
        ('e003_sstar_eta050', 0.03, 'e003_sstar', 0.5, False),
    ]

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
                print(f'[35G-Resume {img_idx+1:2d}/{len(selected_items)}] 复用已落盘 {item["name"]}', flush=True)
                continue

        if exp_dir.exists():
            shutil.rmtree(exp_dir)
        exp = s35.crop_experiment(sub_args, prepared, item, exp_dir, seen)
        u_base = item['base_grid'].to(device).float()
        u32_base = s32.expand8(u_base)
        uniform_cache = {}

        # 1) 真实 0B 与 2B 基准，获取实际基础匹配尺度 s*(u_base)
        b_0, tr_b0 = s35e.measure_oracle_cached(
            args, exp, 'base_0B', u32_base, overhead=0, uniform_cache=uniform_cache, fixed_scale=0, keep_bin=(img_idx == 0))
        b_2, tr_b2 = s35e.measure_oracle_cached(
            args, exp, 'base_2B', u32_base, overhead=2, uniform_cache=uniform_cache, fixed_scale=None, keep_bin=(img_idx == 0))
        s_star_base = int(b_2['scale_q8'])
        base_log2_0 = tr_b0['delta'].float().log2()
        base_log2_2 = tr_b2['delta'].float().log2()

        # 2) 为该图全部待测尺度（{-1, 0, +1} ∪ {s*}）独立计算各自基础 RD 与基础整数符号
        scales_to_eval = sorted(set(BASE_SCALES) | {s_star_base})
        scale_baselines = {
            sq: s35f.eval_hard_objective_at_scale(args, model, metrics, lut, exp.ref, exp.source, u_base, sq)
            for sq in scales_to_eval
        }

        if img_idx == 0:
            ref_b0, tr_r0 = s33.measure_compact_with_trace(args, exp, 'ref_uncached_0B', 'oracle', u32_base, 0)
            ref_b2, tr_r2 = s33.measure_compact_with_trace(args, exp, 'ref_uncached_2B', 'oracle', u32_base, 2)
            assert (exp.out / 'ref_uncached_0B.bin').read_bytes() == (exp.out / 'base_0B.bin').read_bytes()
            assert (exp.out / 'ref_uncached_2B.bin').read_bytes() == (exp.out / 'base_2B.bin').read_bytes()
            s33.assert_oracle_hz_equivalence(ref_b0, tr_r0, b_0, tr_b0, '35G:cache_0B')
            s33.assert_oracle_hz_equivalence(ref_b2, tr_r2, b_2, tr_b2, '35G:cache_2B')
            for fn in ('base_0B.bin', 'base_2B.bin', 'ref_uncached_0B.bin', 'ref_uncached_2B.bin'):
                (exp.out / fn).unlink(missing_ok=True)
            checks_passed = True

        # 3) 逐幅度 × 逐坐标 × 逐尺度测量硬量化动作价值与符号翻转集合
        cells = [
            {
                'local_idx': loc_i, 'flat_idx': int(r * 8 + c), 'r': int(r), 'c': int(c),
                'flip_stats': {
                    et: {
                        side: {'n_flips': {}, 'jaccard_vs_s0': {}, 'signed_jaccard_vs_s0': {}}
                        for side in ('minus', 'plus')
                    }
                    for et in EPS_TAGS.values()
                },
            }
            for loc_i, (r, c) in enumerate(sampled_coords)
        ]
        transform_checks = {}
        max_e003_diff = 0.0

        for eps in EPS_LIST:
            et = EPS_TAGS[eps]
            n_clamped = 0
            max_g = 0.0
            max_diff = 0.0
            for loc_i, (r, c) in enumerate(sampled_coords):
                cell = cells[loc_i]
                for side, sign in (('minus', -1.0), ('plus', +1.0)):
                    du_s = torch.zeros_like(u_base)
                    du_s[0, 0, r, c] = sign * eps
                    g_pert = u_base + du_s
                    u32_pert = s32.expand8(g_pert)
                    u32_comp = s32.expand8(s35.compose_residual_grid8(u_base, du_s, clamp_val=0.5))
                    if bool((g_pert.abs() > 0.5).any()):
                        n_clamped += 1
                    max_g = max(max_g, float(g_pert.abs().max()))
                    max_diff = max(max_diff, float((u32_pert - u32_comp).abs().max()))

                    flips_u = {}
                    flips_s = {}
                    vals_by_sq = {}
                    for sq in scales_to_eval:
                        sb = scale_baselines[sq]
                        ev = s35f.eval_hard_objective_at_scale(args, model, metrics, lut, exp.ref, exp.source, g_pert, sq)
                        vals_by_sq[sq] = float(sb['total'] - ev['total'])
                        fu, fs = s35f.extract_flip_signature(sb['symbols'], ev['symbols'])
                        flips_u[sq] = fu
                        flips_s[sq] = fs

                    for sq in BASE_SCALES:
                        cell[f'{et}_S{sq}_{side}'] = vals_by_sq[sq]
                    cell[f'{et}_sstar_{side}'] = vals_by_sq[s_star_base]
                    cell[f'{et}_m3_{side}'] = float(statistics.mean(vals_by_sq[sq] for sq in BASE_SCALES))

                    if eps == 0.03:
                        cache_v = float((item['v_minus'] if side == 'minus' else item['v_plus'])[0, 0, r, c])
                        max_e003_diff = max(max_e003_diff, abs(vals_by_sq[0] - cache_v))

                    fstat = cell['flip_stats'][et][side]
                    for label_k, sq in (('S-1', -1), ('S0', 0), ('S1', 1), ('sstar', s_star_base)):
                        fstat['n_flips'][label_k] = len(flips_u[sq])
                        fstat['jaccard_vs_s0'][label_k] = s35f.set_jaccard(flips_u[0], flips_u[sq])
                        fstat['signed_jaccard_vs_s0'][label_k] = s35f.set_jaccard(flips_s[0], flips_s[sq])

            transform_checks[et] = {
                'pert_triggers_clamp_frac': float(n_clamped / (2 * len(sampled_coords))),
                'max_abs_g_pert': float(max_g),
                'max_abs_u32_diff_probe_vs_compose': float(max_diff),
            }

        if max_e003_diff > 1e-5:
            raise RuntimeError(f'{item["name"]}: ε=0.03 s=0 与缓存 E0 偏差过大: {max_e003_diff:.3e}')
        if img_idx == 0:
            print(f'[35G-Check] cache .bin bit-exact & ε=0.03 s=0 matches E0 (max_diff={max_e003_diff:.2e}) PASSED!', flush=True)

        # 4) 联合动作真实 0B/2B 码流验收（严格执行与标签同幅度，并配严格匹配的随机扰动）
        orow = {
            'image': item['name'],
            'native': exp.native_row,
            'upd0_0': {**b_0, 'effective_delta_std_32_vs_upd0': 0.0, 'active_count': 0},
            'upd0_2': {**b_2, 'effective_delta_std_32_vs_upd0': 0.0, 'active_count': 0},
        }
        for spec_idx, (name, eps, src_key, eta, make_rand) in enumerate(oracle_specs):
            vm_vec = [c[f'{src_key}_minus'] for c in cells]
            vp_vec = [c[f'{src_key}_plus'] for c in cells]
            du = s35e.build_subset_oracle_delta_u(
                sampled_coords, vm_vec, vp_vec, eps=eps, eta=eta, top_k=PRIMARY_TOP_K, device=device)
            u32_joint = s32.expand8(s35.compose_residual_grid8(u_base, du, clamp_val=0.5))
            n_act = int((du != 0).sum())
            for ov in (0, 2):
                r_j, tr_j = s35e.measure_oracle_cached(
                    args, exp, f'ora_{name}_{ov}', u32_joint,
                    overhead=ov, uniform_cache=uniform_cache, fixed_scale=(0 if ov == 0 else None), keep_bin=False)
                ref_log2 = base_log2_0 if ov == 0 else base_log2_2
                r_j['effective_delta_std_32_vs_upd0'] = float((tr_j['delta'].float().log2() - ref_log2).std(unbiased=False))
                r_j['active_count'] = n_act
                orow[f'ora_{name}_{ov}'] = r_j

            if make_rand:
                du_rand = s35e.matched_random_on_subset(sampled_coords, du, seed=args.seed + 35800 + img_idx * 30 + spec_idx)
                u32_rand = s32.expand8(s35.compose_residual_grid8(u_base, du_rand, clamp_val=0.5))
                for ov in (0, 2):
                    r_r, tr_r = s35e.measure_oracle_cached(
                        args, exp, f'rand_{name}_{ov}', u32_rand,
                        overhead=ov, uniform_cache=uniform_cache, fixed_scale=(0 if ov == 0 else None), keep_bin=False)
                    ref_log2 = base_log2_0 if ov == 0 else base_log2_2
                    r_r['effective_delta_std_32_vs_upd0'] = float((tr_r['delta'].float().log2() - ref_log2).std(unbiased=False))
                    r_r['active_count'] = n_act
                    orow[f'rand_{name}_{ov}'] = r_r

        rec = {
            'img_idx': img_idx,
            'image': item['name'],
            's_star_base': s_star_base,
            'scales_evaluated': scales_to_eval,
            'crop_meta': {k: item['meta'][k] for k in ('name', 'x', 'y', 'crop_seed', 'idx')},
            'sampled_coords': sampled_coords,
            'scale_baselines': {str(sq): {k: v for k, v in sb.items() if k != 'symbols'} for sq, sb in scale_baselines.items()},
            'stream_baselines': {'native': exp.native_row, 'upd0_0': b_0, 'upd0_2': b_2},
            'transform_checks': transform_checks,
            'cells': cells,
        }
        per_image_records.append(rec)
        oracle_rows.append(orow)
        s31.save_atomic(rec_path, {'probe_record': rec, 'oracle_row': orow})

        print(f"[35G {img_idx+1:2d}/{len(selected_items)}] {item['name']} s*={s_star_base:+d} | 2B η=1: "
              f"upd0={b_2['rd_stream_total']:.5f} "
              f"e003(s0/s*)={orow['ora_e003_s0_eta100_2']['rd_stream_total']:.5f}/{orow['ora_e003_sstar_eta100_2']['rd_stream_total']:.5f} "
              f"e015(s0/m3/s*)={orow['ora_e015_s0_eta100_2']['rd_stream_total']:.5f}/{orow['ora_e015_m3_eta100_2']['rd_stream_total']:.5f}/{orow['ora_e015_sstar_eta100_2']['rd_stream_total']:.5f} "
              f"e025(s0/s*)={orow['ora_e025_s0_eta100_2']['rd_stream_total']:.5f}/{orow['ora_e025_sstar_eta100_2']['rd_stream_total']:.5f}",
              flush=True)

        del exp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5) 汇总跨幅度诊断与全部 Oracle 配对统计
    eps_diagnostics = {et: compute_eps_diagnostics(per_image_records, et) for et in EPS_TAGS.values()}

    labels = ['native', 'upd0_0', 'upd0_2']
    for name, _, _, _, make_rand in oracle_specs:
        labels.extend([f'ora_{name}_0', f'ora_{name}_2'])
        if make_rand:
            labels.extend([f'rand_{name}_0', f'rand_{name}_2'])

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
        for name, _, _, _, make_rand in oracle_specs:
            oracle_paired[f'ora_{name}_{ov}__upd0_{ov}'] = s34.paired_with_rd_total(oracle_rows, f'ora_{name}_{ov}', f'upd0_{ov}', None)
            if make_rand:
                oracle_paired[f'ora_{name}_{ov}__rand_{name}_{ov}'] = s34.paired_with_rd_total(
                    oracle_rows, f'ora_{name}_{ov}', f'rand_{name}_{ov}', None)
        # 宏观 vs 微观直接配对（η=1.0 同条件 + 历史 η=0.5 参照）
        for mac in ('e015', 'e025'):
            for src in ('s0', 'm3', 'sstar'):
                ka, kb = f'ora_{mac}_{src}_eta100_{ov}', f'ora_e003_{src}_eta100_{ov}'
                p = s34.paired_with_rd_total(oracle_rows, ka, kb, None)
                p['delta_active_count_mean'] = float(oracle_means[ka]['active_count_mean'] - oracle_means[kb]['active_count_mean'])
                p['delta_eff_std32_mean'] = float(oracle_means[ka]['effective_delta_std_32_vs_upd0'] - oracle_means[kb]['effective_delta_std_32_vs_upd0'])
                oracle_paired[f'{ka}__{kb}'] = p
            for src in ('s0', 'sstar'):
                ka, kb = f'ora_{mac}_{src}_eta100_{ov}', f'ora_e003_{src}_eta050_{ov}'
                oracle_paired[f'{ka}__{kb}'] = s34.paired_with_rd_total(oracle_rows, ka, kb, None)

    summary = {
        'protocol': {
            'n_images': len(selected_items),
            'n_coords_per_image': int(args.n_coords),
            'eps_list': list(EPS_LIST),
            'primary_macro_eps': 0.15,
            'auxiliary_macro_eps': 0.25,
            'micro_control_eps': 0.03,
            'base_scales_q8': list(BASE_SCALES),
            'oracle_top_k': PRIMARY_TOP_K,
            'primary_eta': 1.0,
            'primary_comparisons_2B': [
                'ora_e015_s0_eta100_2__upd0_2',
                'ora_e015_s0_eta100_2__rand_e015_s0_eta100_2',
                'ora_e015_s0_eta100_2__ora_e003_s0_eta100_2',
                'ora_e015_sstar_eta100_2__upd0_2',
                'ora_e015_sstar_eta100_2__rand_e015_sstar_eta100_2',
                'ora_e015_sstar_eta100_2__ora_e003_sstar_eta100_2',
            ],
            'images': [it['name'] for it in selected_items],
            'checks_passed': bool(checks_passed),
        },
        'eps_diagnostics': eps_diagnostics,
        'oracle_means': oracle_means,
        'oracle_byte_stats': oracle_byte_stats,
        'oracle_paired': oracle_paired,
    }
    s31.save_atomic(out_dir / 'macro_raw.json', {'per_image_records': per_image_records, 'oracle_rows': oracle_rows})
    s31.save_atomic(out_dir / 'summary.json', summary)
    print('STAGE 35G COMPLETE', flush=True)
    return summary


# ------------------------- 3. CLI 与入口 -------------------------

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
        'eps_list': list(EPS_LIST),
        'base_scales_q8': list(BASE_SCALES),
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
    }
    if args.resume and cfg_path.is_file():
        old_cfg = json.loads(cfg_path.read_text())
        for key in ('fingerprints', 'n_images', 'n_coords', 'seed', 'eps_list', 'base_scales_q8'):
            if old_cfg.get(key) != new_cfg.get(key):
                raise RuntimeError(f'--resume 配置校验失败 ({key} 不一致)，拒绝混用旧断点目录！')
    else:
        s31.save_atomic(cfg_path, new_cfg)

    run_stage35g(args, prepared, train_items)


if __name__ == '__main__':
    main()
