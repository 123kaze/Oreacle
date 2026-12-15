#!/usr/bin/env python3
"""第 36A 阶段：迭代联合率失真优化（Iterative Joint RDO on Frozen OneDC 8×8 Grid）。

研究目标：
  扩大已验证的冻结 OneDC 空间量化真实压缩收益，摸清当前优化预算下的经验上限，并同时沉淀完整的
  「结构化联合动作 + 真实 2B 完整码流 RD 价值」轨迹数据集，为 Stage 36B（提炼共享候选联合操作）
  与 Stage 37（预测联合动作 RD 价值）直接供数。

严格控制变量设计（独立区分工作点对齐收益 vs 联合方向本身收益 vs 多轮迭代收益 vs 初始地图收益）：
- Native：原版 OneDC 完整码流（0B）
- A 组（Uniform 2B 起点，u^(0)=0）：A_T0 -> A_T1 -> A_T2 -> A_T3 -> A_T4
- B 组（Antithetic 2B 起点，hz.safetensors）：
  - B_History：历史 Stage 34 单轮固定 s=0 FD64 教师（Phase 1 复用并全指标核验 Stage 34 缓存，Phase 2 同口径现算并存候选张量）
  - B_Random_T1：将 B_T1 的 FD64 方向空间打乱并匹配相同上采样标准差，执行完全相同的 6 档真实 2B 线搜（排除纯多候选搜索偶然收益）
  - B_T0 -> B_T1 -> B_T2 -> B_T3 -> B_T4（每轮在当前真实 2B 工作点 s*(u^(t)) 重算 FD64）
- C 组（M2 2B 起点，预锁定探索种子 M2_s2，非挑最佳种子）：C_T0 -> C_T1 -> C_T2 -> C_T3 -> C_T4

工程与防泄漏约束：
- 强制锁定与 Stage 34 一致的 6 档非零步长集合 {0.005, 0.01, 0.02, 0.025, 0.04, 0.06}（含零动作共 7 档），复用 s33.normalize_grid8_to_up_std；
- 首图验证 B_T0 与真实 hz 部署、C_T0 与 s35.measure_causal_compact 真实 M2 因果部署的 .bin / 尺度 / 符号 / LPIPS / DISTS 完全一致；
- 每轮记录基础地图最大幅度、单格探测与联合 compose/clamp 路径差异与裁剪触发率；
- 同时报告方法间 4B/8B 配对容差、双方法均满足 Native 目标 4B/8B 容差、以及全轮次共同容差子集收敛曲线；
- 使用 s34.atomic_torch_save 先原子落盘 .pt 张量再原子保存 record.json；断点恢复核对裁块坐标、crop_seed、Stage 31 计划哈希、.pt 完整性并继承首图验收状态。
"""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import statistics
import time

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

DEFAULT_STEP_CANDIDATES = (0.005, 0.01, 0.02, 0.025, 0.04, 0.06)
ARM_NAMES = ('A', 'B', 'C')


# ------------------------- 1. 工作点对齐 FD64、路径审计与严格单调 2B 联合线搜 -------------------------

@torch.no_grad()
def compute_fd64_at_scale(args, model, metrics, lut, ref, source, u_grid, scale_q8, eps=0.03):
    """在指定工作点 (u_grid, scale_q8) 计算 8×8 整图中心有限差分梯度（129 次硬量化前向），同时审计裁剪路径差异。"""
    if eps <= 0:
        raise ValueError(f'fd eps 必须 > 0，收到 {eps}')
    u_f = u_grid.detach().float()
    t0 = time.perf_counter()
    base_ev = s35f.eval_hard_objective_at_scale(args, model, metrics, lut, ref, source, u_f, scale_q8)
    grad = torch.zeros_like(u_f, dtype=torch.float32)
    nonzero_coords = 0
    probe_clamped = 0
    max_probe_vs_compose = 0.0
    base_max_abs = float(u_f.abs().max())

    for idx in range(64):
        r, c = divmod(idx, 8)
        du_m = torch.zeros_like(u_f)
        du_p = torch.zeros_like(u_f)
        du_m[0, 0, r, c] = -eps
        du_p[0, 0, r, c] = +eps
        gm = u_f + du_m
        gp = u_f + du_p
        for g_pert, du_s in ((gm, du_m), (gp, du_p)):
            if bool((g_pert.abs() > 0.5).any()):
                probe_clamped += 1
            u32_p = s32.expand8(g_pert)
            u32_c = s32.expand8(s35.compose_residual_grid8(u_f, du_s, clamp_val=0.5))
            max_probe_vs_compose = max(max_probe_vs_compose, float((u32_p - u32_c).abs().max()))

        evm = s35f.eval_hard_objective_at_scale(args, model, metrics, lut, ref, source, gm, scale_q8)
        evp = s35f.eval_hard_objective_at_scale(args, model, metrics, lut, ref, source, gp, scale_q8)
        if evp['total'] != evm['total']:
            nonzero_coords += 1
        grad[0, 0, r, c] = (float(evp['total']) - float(evm['total'])) / (2.0 * eps)

    grad_zm = grad - grad.mean(dim=(-2, -1), keepdim=True)
    elapsed = time.perf_counter() - t0
    return {
        'grad': grad_zm,
        'grad_up_std': float(s32.expand8(grad_zm).std(unbiased=False)),
        'nonzero_coords': int(nonzero_coords),
        'base_hard': {k: float(v) for k, v in base_ev.items() if k != 'symbols'},
        'fd_forwards': 129,
        'fd_wall_sec': float(elapsed),
        'probe_audit': {
            'base_max_abs': base_max_abs,
            'probe_clamp_trigger_frac': float(probe_clamped / 128.0),
            'probe_vs_compose_max_u32_diff': float(max_probe_vs_compose),
        },
    }


def _classify_gain_attribution(cur_row, cand_row, args):
    """拆解候选相对当前起点的完整 RD 收益中失真项与码率项的各自贡献，标出纯码率驱动情形。"""
    d_rd_tot = float(cand_row['rd_stream_total'] - cur_row['rd_stream_total'])
    d_lp = float(cand_row['lpips'] - cur_row['lpips'])
    d_di = float(cand_row['dists'] - cur_row['dists'])
    d_dist = float(args.lpips_weight * d_lp + args.dists_weight * d_di)
    d_rate_rd = float(d_rd_tot - d_dist)
    rate_driven = bool((d_rd_tot < 0.0) and (d_dist > 0.0))
    return {
        'v_rd_total': float(-d_rd_tot),
        'v_dist': float(-d_dist),
        'v_rate_rd': float(-d_rate_rd),
        'd_lpips': d_lp,
        'd_dists': d_di,
        'd_bytes': int(cand_row['actual_bytes'] - cur_row['actual_bytes']),
        'rate_driven_gain': rate_driven,
    }


def _select_best_monotonic_candidate(cur_row, cand_entries):
    """严格单调接受：仅当存在候选严格满足 rd_stream_total < cur_row['rd_stream_total'] 时更新，否则保留零动作。"""
    best_entry = cand_entries[0]  # index 0 固定为 step_std=0.0 零动作
    for ent in cand_entries[1:]:
        if ent['row']['rd_stream_total'] < best_entry['row']['rd_stream_total']:
            best_entry = ent
    return best_entry, (best_entry['step_std'] > 0.0)


@torch.no_grad()
def line_search_direction_2b(args, exp, u_curr, cur_row, cur_tr, direction_grid, *,
                             step_candidates, uniform_cache, prefix, base_log2_t0):
    """沿给定 8×8 方向（内部按 -direction 归一化，调用方传入梯度 g）执行 7 档真实 2B 严格单调线搜。"""
    t_ls = time.perf_counter()
    dir_zm = direction_grid.detach().float()
    dir_zm = dir_zm - dir_zm.mean(dim=(-2, -1), keepdim=True)
    dir_up_std = float(s32.expand8(dir_zm).std(unbiased=False))
    zero_dir = dir_up_std <= 1e-12

    cand_records = [{
        'cand_idx': 0,
        'step_std': 0.0,
        'action_delta_grid8': torch.zeros_like(u_curr).cpu(),
        'cand_grid8': u_curr.detach().float().cpu(),
        'row': dict(cur_row),
        'trace': cur_tr,
        **_classify_gain_attribution(cur_row, cur_row, args),
        'accepted': False,
    }]

    stream_trials = 0
    joint_clamped = 0
    joint_max_abs = float(u_curr.abs().max())
    if not zero_dir:
        for k_idx, s_val in enumerate(step_candidates, start=1):
            step = s33.normalize_grid8_to_up_std(-dir_zm, float(s_val))
            raw_sum = u_curr.detach().float() + step
            if bool((raw_sum.abs() > 0.5).any()):
                joint_clamped += 1
            joint_max_abs = max(joint_max_abs, float(raw_sum.abs().max()))
            cand_grid = s35.compose_residual_grid8(u_curr, step, clamp_val=0.5)
            delta_actual = (cand_grid - u_curr.detach().float()).detach()
            lbl = f'{prefix}_s{s_val:.4f}'.replace('.', 'p')
            row, tr = s35e.measure_oracle_cached(
                args, exp, lbl, s32.expand8(cand_grid),
                overhead=2, uniform_cache=uniform_cache, fixed_scale=None, keep_bin=False,
            )
            diff_base = float(cur_row['rd_stream_total'] - cur_row['rd_stream_y'])
            diff_cand = float(row['rd_stream_total'] - row['rd_stream_y'])
            if abs(diff_base - diff_cand) > 1e-9:
                raise RuntimeError(f'{lbl}: rd_stream_total 与 rd_stream_y 差值非常数 ({diff_base} vs {diff_cand})')
            row['effective_delta_std_32_vs_t0'] = float((tr['delta'].float().log2() - base_log2_t0).std(unbiased=False))
            stream_trials += int(row['trials'])
            cand_records.append({
                'cand_idx': k_idx,
                'step_std': float(s_val),
                'action_delta_grid8': delta_actual.cpu(),
                'cand_grid8': cand_grid.detach().float().cpu(),
                'row': row,
                'trace': tr,
                **_classify_gain_attribution(cur_row, row, args),
                'accepted': False,
            })

    best_ent, accepted_nonzero = _select_best_monotonic_candidate(cur_row, cand_records)
    best_ent['accepted'] = True
    if best_ent['row']['rd_stream_total'] > cur_row['rd_stream_total'] + 1e-12:
        raise RuntimeError(f'{prefix}: 违反严格单调不退化约束！')

    if zero_dir:
        status = 'search_saturated_zero_fd_gradient'
    elif not accepted_nonzero:
        status = 'search_saturated_in_current_fd_direction'
    else:
        status = 'accepted_improvement'

    ls_wall = time.perf_counter() - t_ls
    cand_json = []
    cand_tensors = []
    for c in cand_records:
        r = c['row']
        cand_json.append({
            'cand_idx': int(c['cand_idx']),
            'step_std': float(c['step_std']),
            'accepted': bool(c['accepted']),
            'rd_stream_total': float(r['rd_stream_total']),
            'rd_stream_y': float(r['rd_stream_y']),
            'lpips': float(r['lpips']),
            'dists': float(r['dists']),
            'psnr_db': float(r['psnr_db']),
            'ms_ssim': float(r['ms_ssim']),
            'actual_bytes': int(r['actual_bytes']),
            'byte_err': int(r['byte_err']),
            'scale_q8': int(r['scale_q8']),
            'trials': int(r['trials']),
            'effective_std': float(r['effective_std']),
            'effective_delta_std_32_vs_t0': float(r.get('effective_delta_std_32_vs_t0', 0.0)),
            'v_rd_total': float(c['v_rd_total']),
            'v_dist': float(c['v_dist']),
            'v_rate_rd': float(c['v_rate_rd']),
            'd_lpips': float(c['d_lpips']),
            'd_dists': float(c['d_dists']),
            'd_bytes': int(c['d_bytes']),
            'rate_driven_gain': bool(c['rate_driven_gain']),
        })
        cand_tensors.append({
            'step_std': float(c['step_std']),
            'accepted': bool(c['accepted']),
            'action_delta_grid8': c['action_delta_grid8'],
            'cand_grid8': c['cand_grid8'],
            'v_rd_total': float(c['v_rd_total']),
            'v_dist': float(c['v_dist']),
            'v_rate_rd': float(c['v_rate_rd']),
            'byte_err': int(r['byte_err']),
            'scale_q8': int(r['scale_q8']),
        })

    return {
        'next_grid': best_ent['cand_grid8'].to(u_curr.device),
        'next_row': best_ent['row'],
        'next_trace': best_ent['trace'],
        'accepted_nonzero': bool(accepted_nonzero),
        'chosen_step_std': float(best_ent['step_std']),
        'status': status,
        'stream_2b_trials': int(stream_trials),
        'stream_2b_wall_sec': float(ls_wall),
        'joint_audit': {
            'joint_cand_clamp_trigger_frac': float(joint_clamped / max(len(step_candidates), 1)),
            'joint_cand_max_abs': float(joint_max_abs),
        },
        'v_rd_total_accepted': float(best_ent['v_rd_total']),
        'v_dist_accepted': float(best_ent['v_dist']),
        'rate_driven_gain': bool(best_ent['rate_driven_gain']),
        'candidates_json': cand_json,
        'candidates_tensors': cand_tensors,
    }


@torch.no_grad()
def run_one_joint_rdo_round(args, model, metrics, lut, exp, u_curr, cur_row, cur_tr, *,
                            scale_for_fd, step_candidates, uniform_cache, prefix, base_log2_t0):
    """执行单轮工作点 FD64 + 真实 2B 完整步长集合线搜，分离记录 FD 前向与真实编解码成本。"""
    fd_info = compute_fd64_at_scale(args, model, metrics, lut, exp.ref, exp.source, u_curr, scale_for_fd, eps=args.fd_eps)
    g_fd = fd_info['grad']
    ls = line_search_direction_2b(
        args, exp, u_curr, cur_row, cur_tr, g_fd,
        step_candidates=step_candidates, uniform_cache=uniform_cache, prefix=prefix, base_log2_t0=base_log2_t0,
    )
    total_wall = float(fd_info['fd_wall_sec'] + ls['stream_2b_wall_sec'])
    return {
        'next_grid': ls['next_grid'],
        'next_row': ls['next_row'],
        'next_trace': ls['next_trace'],
        'g_fd64': g_fd,
        'accepted_nonzero': ls['accepted_nonzero'],
        'chosen_step_std': ls['chosen_step_std'],
        'status': ls['status'],
        'round_summary': {
            'scale_for_fd': int(scale_for_fd),
            'fd_nonzero_coords': fd_info['nonzero_coords'],
            'fd_grad_up_std': fd_info['grad_up_std'],
            'fd_forwards': int(fd_info['fd_forwards']),
            'fd_wall_sec': float(fd_info['fd_wall_sec']),
            'stream_2b_trials': int(ls['stream_2b_trials']),
            'stream_2b_wall_sec': float(ls['stream_2b_wall_sec']),
            'total_wall_sec': total_wall,
            'path_audit': {**fd_info['probe_audit'], **ls['joint_audit']},
            'status': ls['status'],
            'chosen_step_std': ls['chosen_step_std'],
            'v_rd_total_accepted': ls['v_rd_total_accepted'],
            'v_dist_accepted': ls['v_dist_accepted'],
            'rate_driven_gain': ls['rate_driven_gain'],
            'candidates': ls['candidates_json'],
        },
        'round_tensors': {
            'scale_for_fd': int(scale_for_fd),
            'u_before': u_curr.detach().float().cpu(),
            'g_fd64': g_fd.detach().float().cpu(),
            'u_after': ls['next_grid'].detach().float().cpu(),
            'chosen_step_std': ls['chosen_step_std'],
            'candidates': ls['candidates_tensors'],
        },
    }


@torch.no_grad()
def run_arm_trajectory(args, model, metrics, lut, exp, u_init, *, arm_name, max_rounds, step_candidates,
                       uniform_cache, keep_t0_bin=False):
    """对单个起点执行 T = 0..max_rounds 严格单调迭代联合优化，分离记录 FD / 2B 搜索 / 总耗时。"""
    u_curr = u_init.detach().float().clone()
    t0_s = time.perf_counter()
    r0, tr0 = s35e.measure_oracle_cached(
        args, exp, f'{arm_name}_T0', s32.expand8(u_curr),
        overhead=2, uniform_cache=uniform_cache, fixed_scale=None, keep_bin=keep_t0_bin,
    )
    t0_wall = time.perf_counter() - t0_s
    base_log2_t0 = tr0['delta'].float().log2()
    r0['effective_delta_std_32_vs_t0'] = 0.0
    cur_row, cur_tr = r0, tr0

    round_rows = {'T0': cur_row}
    round_logs = []
    round_tensors = []
    cum_fd_fwds = 0
    cum_fd_wall = 0.0
    cum_2b_trials = int(r0['trials'])
    cum_2b_wall = float(t0_wall)
    saturated = False
    saturated_at = None
    first_round_g_fd64 = None

    for t in range(1, max_rounds + 1):
        if saturated:
            round_rows[f'T{t}'] = dict(cur_row)
            round_logs.append({
                'round': t,
                'status': f'carried_forward_after_saturation_at_T{saturated_at}',
                'scale_for_fd': int(cur_row['scale_q8']),
                'fd_forwards': 0, 'fd_wall_sec': 0.0,
                'stream_2b_trials': 0, 'stream_2b_wall_sec': 0.0, 'total_wall_sec': 0.0,
                'cum_fd_forwards': cum_fd_fwds, 'cum_fd_wall_sec': cum_fd_wall,
                'cum_2b_trials': cum_2b_trials, 'cum_2b_wall_sec': cum_2b_wall,
                'cum_total_wall_sec': float(cum_fd_wall + cum_2b_wall),
                'path_audit': None, 'chosen_step_std': 0.0,
                'v_rd_total_accepted': 0.0, 'v_dist_accepted': 0.0,
                'rate_driven_gain': False, 'candidates': [],
            })
            continue

        out = run_one_joint_rdo_round(
            args, model, metrics, lut, exp, u_curr, cur_row, cur_tr,
            scale_for_fd=int(cur_row['scale_q8']),
            step_candidates=step_candidates,
            uniform_cache=uniform_cache,
            prefix=f'{arm_name}_T{t}',
            base_log2_t0=base_log2_t0,
        )
        if t == 1:
            first_round_g_fd64 = out['g_fd64'].detach().clone()
        u_curr = out['next_grid']
        cur_row = out['next_row']
        cur_tr = out['next_trace']
        rs = out['round_summary']
        cum_fd_fwds += int(rs['fd_forwards'])
        cum_fd_wall += float(rs['fd_wall_sec'])
        cum_2b_trials += int(rs['stream_2b_trials'])
        cum_2b_wall += float(rs['stream_2b_wall_sec'])
        if not out['accepted_nonzero']:
            saturated = True
            saturated_at = t

        round_rows[f'T{t}'] = dict(cur_row)
        round_logs.append({
            'round': t,
            **rs,
            'cum_fd_forwards': cum_fd_fwds,
            'cum_fd_wall_sec': cum_fd_wall,
            'cum_2b_trials': cum_2b_trials,
            'cum_2b_wall_sec': cum_2b_wall,
            'cum_total_wall_sec': float(cum_fd_wall + cum_2b_wall),
        })
        round_tensors.append({'round': t, **out['round_tensors']})

    return {
        'arm': arm_name,
        'rows': round_rows,
        't0_trace': tr0,
        'first_round_g_fd64': first_round_g_fd64,
        'round_logs': round_logs,
        'round_tensors': round_tensors,
        'saturated_at_round': saturated_at,
        'u_init': u_init.detach().float().cpu(),
        'u_final': u_curr.detach().float().cpu(),
        'total_cost': {
            'fd_forwards': cum_fd_fwds, 'fd_wall_sec': cum_fd_wall,
            'stream_2b_trials': cum_2b_trials, 'stream_2b_wall_sec': cum_2b_wall,
            'total_wall_sec': float(cum_fd_wall + cum_2b_wall),
        },
    }


# ------------------------- 2. 容差分析与 Phase 2 样本隔离辅助 -------------------------

def paired_with_native_target_tol(rows, left, right, tol):
    """要求 left 与 right 各自相对 Native 的绝对字节误差均 <= tol 的严格目标容差配对统计。"""
    kept = []
    excluded = []
    for r in rows:
        nat_b = int(r['native']['actual_bytes'])
        ok_l = True if left == 'native' else abs(int(r[left]['actual_bytes']) - nat_b) <= int(tol)
        ok_r = True if right == 'native' else abs(int(r[right]['actual_bytes']) - nat_b) <= int(tol)
        if ok_l and ok_r:
            kept.append(r)
        else:
            excluded.append(r['image'])
    if not kept:
        return {'n': 0, 'excluded': excluded, 'tolerance_vs_native': int(tol)}
    res = s34.paired_with_rd_total(kept, left, right, None)
    res['excluded'] = excluded
    res['tolerance_vs_native'] = int(tol)
    return res


def compute_common_native_tol_curves(rows, max_rounds, tol):
    """在所有轮次 T0..T_max 均同时满足 |B - B_native| <= tol 的共同图像子集上，计算收敛曲线均值。"""
    out = {}
    for arm in ARM_NAMES:
        keys = [f'{arm}_T{t}' for t in range(0, max_rounds + 1)]
        if arm == 'B':
            keys = ['B_History', 'B_Random_T1', *keys]
        kept = [
            r for r in rows
            if all(abs(int(r[k]['actual_bytes']) - int(r['native']['actual_bytes'])) <= int(tol) for k in keys)
        ]
        out[arm] = {
            'n_common_images': len(kept),
            'images': [r['image'] for r in kept],
            'means': (
                {k: s33.average_metric_rows([r[k] for r in kept]) for k in ['native', *keys]}
                if kept else {}
            ),
        }
    return out


def select_phase2_confirmation_crops(splits, stage34_train_items, n_confirm, seed, stage31_plan_path=None):
    """为 Phase 2 选择 16 张教师库外确认样本，自动核查 Stage 31 计划并准确标注未见范围。"""
    s34_names = {it['name'] for it in stage34_train_items}
    s31_names = set()
    s31_crop_keys = set()
    s31_checked = False
    s31_sha256 = None
    if stage31_plan_path and Path(stage31_plan_path).is_file():
        s31_sha256 = base.sha256(Path(stage31_plan_path))
        pl = json.loads(Path(stage31_plan_path).read_text())
        s31_names = {row[0] for row in pl}
        s31_crop_keys = {(row[0], int(row[1]), int(row[2])) for row in pl}
        s31_checked = True

    train_records = splits['train']
    fully_unseen = [r for r in train_records if r['name'] not in s34_names and r['name'] not in s31_names]
    outside_s34 = [r for r in train_records if r['name'] not in s34_names]

    if s31_checked and len(fully_unseen) >= n_confirm:
        pool = fully_unseen
        provenance = 'fully_unseen_by_stage31_and_stage34_and_m2'
    else:
        pool = outside_s34
        provenance = (
            'outside_stage34_teacher_bank_distinct_coord_crops_from_stage31_possible_spatial_overlap'
            if s31_checked else 'outside_stage34_teacher_bank_stage31_plan_not_provided'
        )

    if len(pool) < n_confirm:
        raise RuntimeError(f'Phase 2 可用候选图不足: 需要 {n_confirm}，实际 {len(pool)}')

    raw_crops = fit.choose_crops(pool, 512, min(len(pool), n_confirm * 3), seed + 36100)
    chosen = []
    used_names = set()
    for r, x, y in raw_crops:
        if r['name'] in used_names or (r['name'], int(x), int(y)) in s31_crop_keys:
            continue
        used_names.add(r['name'])
        idx = len(chosen)
        chosen.append({
            'name': r['name'],
            'record': r,
            'meta': {'name': r['name'], 'x': int(x), 'y': int(y), 'crop_seed': int(seed + 36201 + idx), 'idx': idx},
        })
        if len(chosen) >= n_confirm:
            break
    if len(chosen) < n_confirm:
        raise RuntimeError(f'未能抽足 {n_confirm} 张无冲突 Phase 2 裁块')
    return chosen, {
        'provenance': provenance,
        'stage31_plan_checked': s31_checked,
        'stage31_plan_sha256': s31_sha256,
        'stage31_unique_imgs': len(s31_names),
        'stage34_unique_imgs': len(s34_names),
        'fully_unseen_pool_size': len(fully_unseen),
        'n_selected': len(chosen),
        'images': [c['name'] for c in chosen],
    }


def _assert_matches_s34_cached_row(live_row, cached_row, label):
    """严格核对现算行与 Stage 34 历史缓存行在字节数、全局尺度、LPIPS、DISTS、完整 RD 上完全一致。"""
    if int(live_row['actual_bytes']) != int(cached_row['actual_bytes']):
        raise RuntimeError(f'{label}: actual_bytes 不一致 ({live_row["actual_bytes"]} vs {cached_row["actual_bytes"]})')
    if 'scale_q8' in cached_row and int(live_row['scale_q8']) != int(cached_row['scale_q8']):
        raise RuntimeError(f'{label}: scale_q8 不一致 ({live_row["scale_q8"]} vs {cached_row["scale_q8"]})')
    for k in ('lpips', 'dists', 'rd_stream_total'):
        if abs(float(live_row[k]) - float(cached_row[k])) > 1e-6:
            raise RuntimeError(f'{label}: {k} 不一致 ({live_row[k]:.7f} vs {cached_row[k]:.7f})')


# ------------------------- 3. 主流程与统计汇总 -------------------------

def run_stage36a(args, prepared, train_items):
    splits, model, device, metrics, lut, _ = prepared
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    tensor_dir = out_dir / 'trajectories_tensors'
    tensor_dir.mkdir(parents=True, exist_ok=True)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    step_candidates = [float(x) for x in s34.parse_float_list(args.step_candidates) if float(x) > 0.0]
    if tuple(step_candidates) != DEFAULT_STEP_CANDIDATES:
        raise ValueError(f'必须严格锁定历史 6 档非零步长 {DEFAULT_STEP_CANDIDATES}，收到 {tuple(step_candidates)}')

    base_net = s35.load_base(args, prepared)
    m2_head = s35.reload_deployment(args.ckpt_m2, device).requires_grad_(False).eval()
    for k, v in base_net.state_dict().items():
        if not torch.equal(v.cpu(), m2_head.base_net.state_dict()[k].cpu()):
            raise RuntimeError(f'M2 checkpoint 的 base_net.{k} 与 Antithetic 不一致！')
    if not (m2_head.delta_net.use_prob and m2_head.delta_net.objective == 'map_mse'):
        raise RuntimeError('传入的 --ckpt-m2 不是有效的 M2 权重（需 use_prob=True, objective=map_mse）')
    scale_min = float(getattr(model.codec_model.gaussian_encoder, 'scale_min', 0.11))

    if args.phase == 'phase1':
        samples = [{'item': it, 'name': it['name'], 'meta': it['meta'], 'is_cached_s34': True} for it in train_items[:args.n_images]]
        split_info = {
            'phase': 'phase1',
            'provenance': 'stage34_first_n_train_teachers_exploratory_note_m2_trained_on_64_teachers',
            'n_selected': len(samples),
            'images': [s['name'] for s in samples],
        }
    else:
        chosen, split_info = select_phase2_confirmation_crops(
            splits, train_items, args.n_images, args.seed, args.stage31_plan,
        )
        split_info['phase'] = 'phase2'
        samples = [{'item': None, 'record': c['record'], 'name': c['name'], 'meta': c['meta'], 'is_cached_s34': False} for c in chosen]

    seen = set()
    rows = []
    traj_logs = []
    checks_passed = False

    for img_idx, samp in enumerate(samples):
        name = samp['name']
        meta = samp['meta']
        expected_crop_meta = {k: meta[k] for k in ('name', 'x', 'y', 'crop_seed', 'idx')}
        exp_dir = out_dir / f'img_{img_idx:02d}_{Path(name).stem}'
        rec_path = exp_dir / 'record.json'
        t_path = tensor_dir / f'img_{img_idx:02d}_{Path(name).stem}.pt'

        if args.resume and rec_path.is_file() and t_path.is_file():
            cached = json.loads(rec_path.read_text())
            pt_ok = False
            try:
                pt_check = torch.load(t_path, map_location='cpu', weights_only=True)
                pt_ok = (pt_check.get('image') == name and pt_check.get('crop_meta') == expected_crop_meta)
            except Exception:
                pt_ok = False
            if (pt_ok
                    and cached.get('image') == name
                    and cached.get('crop_meta') == expected_crop_meta
                    and cached.get('max_rounds') == args.max_rounds
                    and cached.get('step_candidates') == step_candidates):
                if img_idx == 0:
                    checks_passed = bool(cached.get('checks_passed', False))
                rows.append(cached['row'])
                traj_logs.append(cached['traj_log'])
                print(f'[36A-Resume {img_idx+1:2d}/{len(samples)}] 校验 .pt 完整并复用 {name}', flush=True)
                continue

        if exp_dir.exists():
            shutil.rmtree(exp_dir)
        if samp['is_cached_s34']:
            exp = s35.crop_experiment(sub_args, prepared, samp['item'], exp_dir, seen)
        else:
            torch.manual_seed(meta['crop_seed'])
            ref = fit.train_tensor((samp['record'], meta['x'], meta['y']), 512, device, seen)
            source = free.source_for(model, ref, meta['crop_seed'])
            exp = s33.CropExperiment(sub_args, model, metrics, lut, ref, source, exp_dir, name)

        pri = s32b.extract_stage33_priors(model, lut, exp.ref, exp.source, verify_causal=True)
        h_f, z_f, mu0, sigma0 = pri['h'], pri['z'], pri['mu0'], pri['sigma0']
        prob6 = s35.extract_prob_summary_6ch(mu0, sigma0, grid_hw=z_f.shape[-2:], scale_min=scale_min)

        u_a0 = torch.zeros((1, 1, 8, 8), device=device, dtype=torch.float32)
        u_b0 = s32b.head_grid8(base_net, h_f, z_f, 'hz').detach().float()
        u_c0 = m2_head.forward_grid8(h_f, z_f, mu0=mu0, sigma0=sigma0, prob6=prob6).detach().float()

        if samp['is_cached_s34']:
            torch.testing.assert_close(u_b0.cpu(), samp['item']['base_grid'].float().cpu(), atol=1e-6, rtol=1e-5)

        uniform_cache = {}
        arm_inits = {'A': u_a0, 'B': u_b0, 'C': u_c0}
        arm_outs = {}
        for arm in ARM_NAMES:
            arm_outs[arm] = run_arm_trajectory(
                args, model, metrics, lut, exp, arm_inits[arm],
                arm_name=arm, max_rounds=args.max_rounds, step_candidates=step_candidates,
                uniform_cache=uniform_cache, keep_t0_bin=(img_idx == 0),
            )

        # 首图强断言：
        # 1) A_T0/B_T0/C_T0 缓存 vs 无缓存 .bin 比特一致；
        # 2) B_T0 vs 原生 hz 部署路径 .bin/符号/尺度/感知指标一致；
        # 3) C_T0 vs s35.measure_causal_compact 真实 M2 因果部署路径 .bin/符号/尺度/感知指标一致。
        if img_idx == 0:
            for arm in ARM_NAMES:
                ref_r, ref_tr = s33.measure_compact_with_trace(
                    args, exp, f'ref_uncached_{arm}_T0', 'oracle', s32.expand8(arm_inits[arm]), 2)
                assert (exp.out / f'ref_uncached_{arm}_T0.bin').read_bytes() == (exp.out / f'{arm}_T0.bin').read_bytes()
                s33.assert_oracle_hz_equivalence(ref_r, ref_tr, arm_outs[arm]['rows']['T0'], arm_outs[arm]['t0_trace'], f'36A:cache_{arm}')

            b_dep, tr_b_dep = s33.measure_compact_with_trace(args, exp, 'B_T0_deployed_hz', 'hz', base_net, 2)
            assert (exp.out / 'B_T0_deployed_hz.bin').read_bytes() == (exp.out / 'B_T0.bin').read_bytes()
            s33.assert_oracle_hz_equivalence(b_dep, tr_b_dep, arm_outs['B']['rows']['T0'], arm_outs['B']['t0_trace'], '36A:B_T0_deployed_hz')

            c_dep, tr_c_dep = s35.measure_causal_compact(args, exp, 'C_T0_deployed_m2', m2_head, 2)
            assert (exp.out / 'C_T0_deployed_m2.bin').read_bytes() == (exp.out / 'C_T0.bin').read_bytes()
            s33.assert_oracle_hz_equivalence(c_dep, tr_c_dep, arm_outs['C']['rows']['T0'], arm_outs['C']['t0_trace'], '36A:C_T0_deployed_m2')

            for fn in ('A_T0.bin', 'B_T0.bin', 'C_T0.bin', 'ref_uncached_A_T0.bin', 'ref_uncached_B_T0.bin',
                       'ref_uncached_C_T0.bin', 'B_T0_deployed_hz.bin', 'C_T0_deployed_m2.bin'):
                (exp.out / fn).unlink(missing_ok=True)
            checks_passed = True
            print('[36A-Check] cache .bin + B_T0(hz) + C_T0(causal M2) deployed bit-exact PASSED!', flush=True)

        # Phase 1 加强核验：B_T0 必须与 Stage 34 历史 base_start_2 完全一致
        b0_row = arm_outs['B']['rows']['T0']
        b0_tr = arm_outs['B']['t0_trace']
        b0_log2 = b0_tr['delta'].float().log2()
        if samp['is_cached_s34']:
            _assert_matches_s34_cached_row(b0_row, samp['item']['stream_evals']['base_start_2'], f'{name}:B_T0_vs_s34')

        # B_History：历史 Stage 34 单轮固定 s=0 FD64 对照（Phase 1 复算全指标核验；Phase 2 同口径现算并存候选张量）
        b_hist_tensors = None
        if samp['is_cached_s34']:
            u_b_hist = samp['item']['u_teacher_ls'].to(device).float()
            r_bh, tr_bh = s35e.measure_oracle_cached(
                args, exp, 'B_History', s32.expand8(u_b_hist),
                overhead=2, uniform_cache=uniform_cache, fixed_scale=None, keep_bin=False,
            )
            _assert_matches_s34_cached_row(r_bh, samp['item']['stream_evals']['teacher_fd64_ls_2'], f'{name}:B_History_vs_s34')
            r_bh['effective_delta_std_32_vs_t0'] = float((tr_bh['delta'].float().log2() - b0_log2).std(unbiased=False))
            b_hist_meta = {
                'source': 'reused_verified_stage34_cache', 'scale_for_fd': 0,
                **_classify_gain_attribution(b0_row, r_bh, args),
            }
        else:
            bh_out = run_one_joint_rdo_round(
                args, model, metrics, lut, exp, u_b0, b0_row, b0_tr,
                scale_for_fd=0, step_candidates=step_candidates, uniform_cache=uniform_cache,
                prefix='B_History_s0', base_log2_t0=b0_log2,
            )
            u_b_hist = bh_out['next_grid']
            r_bh = bh_out['next_row']
            b_hist_meta = {'source': 'computed_live_fixed_s0', **bh_out['round_summary']}
            b_hist_tensors = bh_out['round_tensors']

        # B_Random_T1：匹配 B_T1 FD64 方向幅度的空间随机方向 + 同 6 档真实 2B 线搜（零额外 FD 前向）
        g_b1 = arm_outs['B']['first_round_g_fd64']
        g_b1_rand = s33.shuffle_grid8(g_b1, seed=args.seed + 36900 + img_idx)
        br_out = line_search_direction_2b(
            args, exp, u_b0, b0_row, b0_tr, g_b1_rand,
            step_candidates=step_candidates, uniform_cache=uniform_cache,
            prefix='B_Random_T1', base_log2_t0=b0_log2,
        )
        r_br = br_out['next_row']
        b_rand_meta = {
            'shuffle_seed': int(args.seed + 36900 + img_idx),
            'status': br_out['status'],
            'chosen_step_std': br_out['chosen_step_std'],
            'stream_2b_trials': br_out['stream_2b_trials'],
            'stream_2b_wall_sec': br_out['stream_2b_wall_sec'],
            'v_rd_total_accepted': br_out['v_rd_total_accepted'],
            'v_dist_accepted': br_out['v_dist_accepted'],
            'rate_driven_gain': br_out['rate_driven_gain'],
            'candidates': br_out['candidates_json'],
        }
        b_rand_tensors = {
            'u_before': u_b0.detach().float().cpu(),
            'g_rand': g_b1_rand.detach().float().cpu(),
            'u_after': br_out['next_grid'].detach().float().cpu(),
            'chosen_step_std': br_out['chosen_step_std'],
            'candidates': br_out['candidates_tensors'],
        }

        row = {'image': name, 'native': exp.native_row, 'B_History': r_bh, 'B_Random_T1': r_br}
        for arm in ARM_NAMES:
            for t in range(0, args.max_rounds + 1):
                row[f'{arm}_T{t}'] = arm_outs[arm]['rows'][f'T{t}']

        traj_log = {
            'img_idx': img_idx,
            'image': name,
            'crop_meta': expected_crop_meta,
            'B_History_meta': b_hist_meta,
            'B_Random_T1_meta': b_rand_meta,
            'arms': {
                arm: {
                    'saturated_at_round': arm_outs[arm]['saturated_at_round'],
                    'total_cost': arm_outs[arm]['total_cost'],
                    'rounds': arm_outs[arm]['round_logs'],
                }
                for arm in ARM_NAMES
            },
        }

        # 先原子保存完整张量 .pt，再原子保存 record.json 作为完成标记（避免中断留下半截损坏张量）
        s34.atomic_torch_save({
            'image': name,
            'crop_meta': expected_crop_meta,
            'causal_priors': {'h': h_f.cpu(), 'z': z_f.cpu(), 'mu0': mu0.half().cpu(), 'sigma0': sigma0.half().cpu(), 'prob6': prob6.cpu()},
            'u_B_History': u_b_hist.detach().float().cpu(),
            'B_History_round_tensors': b_hist_tensors,
            'B_Random_T1_tensors': b_rand_tensors,
            'arms': {
                arm: {
                    'u_init': arm_outs[arm]['u_init'],
                    'u_final': arm_outs[arm]['u_final'],
                    'rounds': arm_outs[arm]['round_tensors'],
                }
                for arm in ARM_NAMES
            },
        }, t_path)
        s31.save_atomic(rec_path, {
            'image': name, 'crop_meta': expected_crop_meta,
            'max_rounds': args.max_rounds, 'step_candidates': step_candidates,
            'checks_passed': bool(checks_passed if img_idx == 0 else True),
            'row': row, 'traj_log': traj_log,
        })

        rows.append(row)
        traj_logs.append(traj_log)
        tmax = f'T{args.max_rounds}'
        print(f"[36A {img_idx+1:2d}/{len(samples)}] {name} nat={row['native']['rd_stream_total']:.5f} | "
              f"A(0/1/{args.max_rounds})={row['A_T0']['rd_stream_total']:.5f}/{row['A_T1']['rd_stream_total']:.5f}/{row[f'A_{tmax}']['rd_stream_total']:.5f} | "
              f"B(0/H/R1/1/{args.max_rounds})={row['B_T0']['rd_stream_total']:.5f}/{row['B_History']['rd_stream_total']:.5f}/{row['B_Random_T1']['rd_stream_total']:.5f}/{row['B_T1']['rd_stream_total']:.5f}/{row[f'B_{tmax}']['rd_stream_total']:.5f} | "
              f"C(0/1/{args.max_rounds})={row['C_T0']['rd_stream_total']:.5f}/{row['C_T1']['rd_stream_total']:.5f}/{row[f'C_{tmax}']['rd_stream_total']:.5f}",
              flush=True)

        del exp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 汇总均值、字节误差、路径审计、分离成本与饱和统计、以及双口径容差配对 95% CI
    labels = ['native', 'B_History', 'B_Random_T1'] + [f'{arm}_T{t}' for arm in ARM_NAMES for t in range(0, args.max_rounds + 1)]
    means = {}
    for lbl in labels:
        mm = s33.average_metric_rows([r[lbl] for r in rows])
        if all('effective_delta_std_32_vs_t0' in r[lbl] for r in rows):
            mm['effective_delta_std_32_vs_t0'] = float(statistics.mean(r[lbl]['effective_delta_std_32_vs_t0'] for r in rows))
        means[lbl] = mm
    byte_stats = {lbl: s33.byte_error_summary(rows, lbl, args.byte_tolerance) for lbl in labels if lbl != 'native'}

    cost_and_sat = {}
    path_audit_summary = {}
    for arm in ARM_NAMES:
        sat_list = [tl['arms'][arm]['saturated_at_round'] for tl in traj_logs]
        per_round = {}
        aud_base_max, aud_probe_clamp, aud_probe_diff, aud_joint_clamp, aud_joint_max = [], [], [], [], []
        for t in range(1, args.max_rounds + 1):
            r_entries = [tl['arms'][arm]['rounds'][t - 1] for tl in traj_logs]
            for e in r_entries:
                pa = e.get('path_audit')
                if pa:
                    aud_base_max.append(float(pa['base_max_abs']))
                    aud_probe_clamp.append(float(pa['probe_clamp_trigger_frac']))
                    aud_probe_diff.append(float(pa['probe_vs_compose_max_u32_diff']))
                    aud_joint_clamp.append(float(pa['joint_cand_clamp_trigger_frac']))
                    aud_joint_max.append(float(pa['joint_cand_max_abs']))
            per_round[f'T{t}'] = {
                'n_accepted_improvement': sum(1 for e in r_entries if e['status'] == 'accepted_improvement'),
                'n_rate_driven_accepted': sum(1 for e in r_entries if e['status'] == 'accepted_improvement' and e['rate_driven_gain']),
                'mean_cum_fd_forwards': float(statistics.mean(e['cum_fd_forwards'] for e in r_entries)),
                'mean_cum_fd_wall_sec': float(statistics.mean(e['cum_fd_wall_sec'] for e in r_entries)),
                'mean_cum_2b_trials': float(statistics.mean(e['cum_2b_trials'] for e in r_entries)),
                'mean_cum_2b_wall_sec': float(statistics.mean(e['cum_2b_wall_sec'] for e in r_entries)),
                'mean_cum_total_wall_sec': float(statistics.mean(e['cum_total_wall_sec'] for e in r_entries)),
            }
        cost_and_sat[arm] = {
            'n_saturated_within_budget': sum(1 for x in sat_list if x is not None),
            'saturated_rounds': sat_list,
            'per_round': per_round,
        }
        path_audit_summary[arm] = {
            'max_base_abs': float(max(aud_base_max)) if aud_base_max else 0.0,
            'mean_probe_clamp_trigger_frac': float(statistics.mean(aud_probe_clamp)) if aud_probe_clamp else 0.0,
            'max_probe_vs_compose_u32_diff': float(max(aud_probe_diff)) if aud_probe_diff else 0.0,
            'mean_joint_cand_clamp_trigger_frac': float(statistics.mean(aud_joint_clamp)) if aud_joint_clamp else 0.0,
            'max_joint_cand_abs': float(max(aud_joint_max)) if aud_joint_max else 0.0,
        }

    tmax = f'T{args.max_rounds}'
    key_pairs = [
        (f'B_{tmax}', 'B_History'),
        (f'B_{tmax}', 'B_T1'),
        ('B_T1', 'B_History'),
        ('B_T1', 'B_Random_T1'),
        ('B_Random_T1', 'B_T0'),
        ('B_Random_T1', 'native'),
        ('B_History', 'B_T0'),
        ('B_History', 'native'),
    ]
    for arm in ARM_NAMES:
        for t in sorted({1, min(2, args.max_rounds), args.max_rounds}):
            key_pairs.append((f'{arm}_T{t}', f'{arm}_T0'))
            key_pairs.append((f'{arm}_T{t}', 'native'))
        if args.max_rounds >= 2:
            key_pairs.append((f'{arm}_T2', f'{arm}_T1'))
        if args.max_rounds >= 4:
            key_pairs.append((f'{arm}_T4', f'{arm}_T1'))
            key_pairs.append((f'{arm}_T4', f'{arm}_T2'))
        elif args.max_rounds >= 3:
            key_pairs.append((f'{arm}_{tmax}', f'{arm}_T1'))
    for t in sorted({0, 1, args.max_rounds}):
        key_pairs.extend([(f'B_T{t}', f'A_T{t}'), (f'C_T{t}', f'A_T{t}'), (f'C_T{t}', f'B_T{t}')])

    paired = {}
    seen_pairs = set()
    for l_k, r_k in key_pairs:
        if (l_k, r_k) in seen_pairs or l_k == r_k:
            continue
        seen_pairs.add((l_k, r_k))
        paired[f'{l_k}__{r_k}__all'] = s34.paired_with_rd_total(rows, l_k, r_k, None)
        paired[f'{l_k}__{r_k}__pair_tol8B'] = s34.paired_with_rd_total(rows, l_k, r_k, 8)
        paired[f'{l_k}__{r_k}__pair_tol4B'] = s34.paired_with_rd_total(rows, l_k, r_k, 4)
        paired[f'{l_k}__{r_k}__native_tol8B'] = paired_with_native_target_tol(rows, l_k, r_k, 8)
        paired[f'{l_k}__{r_k}__native_tol4B'] = paired_with_native_target_tol(rows, l_k, r_k, 4)

    common_tol_curves = {
        'native_tol8B': compute_common_native_tol_curves(rows, args.max_rounds, 8),
        'native_tol4B': compute_common_native_tol_curves(rows, args.max_rounds, 4),
    }

    summary = {
        'protocol': {
            'phase': args.phase,
            'n_images': len(samples),
            'max_rounds': int(args.max_rounds),
            'fd_eps': float(args.fd_eps),
            'step_candidates_locked': [0.0, *step_candidates],
            'arms': {
                'A': 'Uniform_2B (u0=0)',
                'B': 'Antithetic_2B (hz.safetensors) + B_History (fixed s=0) + B_Random_T1',
                'C': f'M2_2B ({args.ckpt_m2.name}, pre-locked exploratory seed)',
            },
            'primary_comparisons': [
                f'B_{tmax}__B_History__all',
                f'B_{tmax}__B_T1__all',
                'B_T1__B_History__all',
                'B_T1__B_Random_T1__all',
                f'C_{tmax}__B_{tmax}__all',
                f'A_{tmax}__native__all',
                f'B_{tmax}__native__all',
                f'C_{tmax}__native__all',
            ],
            'split_info': split_info,
            'checks_passed': bool(checks_passed),
        },
        'means': means,
        'byte_error_summary': byte_stats,
        'path_audit_summary': path_audit_summary,
        'cost_and_saturation': cost_and_sat,
        'common_native_tol_curves': common_tol_curves,
        'paired': paired,
    }
    s31.save_atomic(out_dir / 'trajectories_raw.json', {'rows': rows, 'traj_logs': traj_logs})
    s31.save_atomic(out_dir / 'summary.json', summary)
    print('STAGE 36A COMPLETE', flush=True)
    return summary


# ------------------------- 4. CLI 与入口 -------------------------

def validate_args(parser, args):
    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if not (args.teacher_bank_dir / 'manifest.json').is_file():
        parser.error(f'教师库缺少 manifest.json: {args.teacher_bank_dir}')
    if not args.ckpt_antithetic.is_file():
        parser.error(f'--ckpt-antithetic 不存在: {args.ckpt_antithetic}')
    if not args.ckpt_m2.is_file():
        parser.error(f'--ckpt-m2 不存在: {args.ckpt_m2}')
    parsed_steps = tuple(float(x) for x in s34.parse_float_list(args.step_candidates) if float(x) > 0.0)
    if parsed_steps != DEFAULT_STEP_CANDIDATES:
        parser.error(f'--step-candidates 必须严格等于历史 6 档 {DEFAULT_STEP_CANDIDATES}，收到 {parsed_steps}')
    if args.max_rounds < 1 or args.n_images < 1:
        parser.error('--max-rounds 和 --n-images 必须 >= 1')
    if args.output.exists() and not args.resume:
        parser.error('输出目录已存在（如需断点续跑请加 --resume）')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest',
                'teacher-bank-dir', 'ckpt-antithetic', 'ckpt-m2', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--stage31-plan', type=Path, help='Phase 2 传入 Stage 31 plan.json 以核对未见原图与哈希')
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--phase', choices=('phase1', 'phase2'), default='phase1')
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
    parser.add_argument('--step-candidates', type=str, default='0.005,0.01,0.02,0.025,0.04,0.06')
    parser.add_argument('--n-images', type=int, default=8)
    parser.add_argument('--max-rounds', type=int, default=4)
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

    s31_plan_sha = (
        base.sha256(args.stage31_plan)
        if (args.stage31_plan is not None and args.stage31_plan.is_file()) else None
    )

    args.output.mkdir(parents=True, exist_ok=args.resume)
    cfg_path = args.output / 'config.json'
    new_cfg = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'fingerprints': fingerprints,
        'ckpt_m2_sha256': base.sha256(args.ckpt_m2),
        'stage31_plan_sha256': s31_plan_sha,
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
    }
    if args.resume and cfg_path.is_file():
        old_cfg = json.loads(cfg_path.read_text())
        for key in ('fingerprints', 'ckpt_m2_sha256', 'stage31_plan_sha256', 'phase',
                    'n_images', 'max_rounds', 'fd_eps', 'step_candidates', 'seed'):
            if old_cfg.get(key) != new_cfg.get(key):
                raise RuntimeError(f'--resume 配置校验失败 ({key} 不一致)，拒绝混用旧断点目录！')
    else:
        s31.save_atomic(cfg_path, new_cfg)

    run_stage36a(args, prepared, train_items)


if __name__ == '__main__':
    main()
