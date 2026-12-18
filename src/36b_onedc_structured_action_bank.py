#!/usr/bin/env python3
"""第 36B 阶段：共享结构化联合量化动作库与 1B 低信令（3B 总头）可部署验证。

核心目标：
  在不修改冻结 OneDC 主干、零 FD64 前向、零目标图泄漏的前提下，通过固定规模 K=16 的共享联合量化动作库
  与真实 3B 紧凑码流协议（2B 全局尺度 scale_q8 + 1B 候选索引 cand_idx，全额 3B 计入码率匹配与完整 RD），
  检验能否低成本继承 Stage 36A Phase 2 同图教师收益（研发主门槛：完整 RD 恢复率 >= 50%，对应 ~1.96% RD）。

严格控制变量与防泄漏设计：
- 候选提炼/拟合仅使用 Phase 1 的 8 张图（1 图 = 1 独立样本），严禁触碰 Phase 2（16 图，开发验证）及 Kodak/CLIC；
- 三类候选库（R：共享固定随机库 / P：教师 PCA 结构库 / S：共享先验条件库，预锁定 S 为主研究方案）均固定 K=16，
  并共享完全相同的 3 个真实 3B 锚点槽位：
    k=0: Uniform_3B（u=0，非 Native 0B，含 3B 头并重新码率匹配）
    k=1: Antithetic_3B（保留精确 GainHead.forward 部署路径，3B 重新码率匹配）
    k=2: M2_s2_3B（保留精确 ComposedDeployHead.forward 因果部署路径，3B 重新码率匹配）
- 同步报告单候选 2B 基线（Uniform_2B / Antithetic_2B / M2_s2_2B）与 Base3_3B（仅在 {0,1,2} 中选优），
  分离「已有模型多底座互补收益」与「新增 13 个联合动作槽位 k=3..15 的净增益」；
- 独立实现 pack_3b / unpack_3b / measure_bank_compact / independent_decode_3b，不修改已有 0B/2B 接口；
- 所有候选库、特征统计量、权重与协议版本均写入 bank_manifest.json 并做 SHA-256 强校验；
- 首图全部 16 候选 + 全量图像最终选中候选执行独立重载解码器比特级回环验证（verify_trace + RGB8 逐像素相等）；
- 完整保存每张图 × 每个库 × 全部 16 候选的真实 3B RD 价值与 Top-M 剪枝 Regret 曲线（真实排序上限 / 随机排序 /
  Phase 1 固定均值价值排序），直接供 Stage 37 联合动作价值预测学习使用。
"""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import statistics
import struct
import time

import torch
import torch.nn.functional as F


def load_sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f'缺少依赖脚本: {filename}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s36a = load_sibling('stage36a', '36a_onedc_iterative_joint_rdo.py')
s35f, s35e, s35, s34, s33, s32b, s32, s31, free, fit, base = (
    s36a.s35f, s36a.s35e, s36a.s35, s36a.s34, s36a.s33,
    s36a.s32b, s36a.s32, s36a.s31, s36a.free, s36a.fit, s36a.base,
)
rate = s35.rate

PROTOCOL_VERSION = 'stage36b_3b_v1'
ACTION_HDR = struct.Struct('<hB')  # 2B signed int16 scale_q8 + 1B uint8 cand_idx = 3B
BANK_SIZE = 16
ALL_BANKS = ('R', 'P', 'S')
PRELOCKED_PRIMARY_BANK = 'S'
CLAMP_VAL = 0.5
DEGENERACY_EPS = 1e-6
DEFAULT_RIDGE_LAMBDA = 100.0
TOPM_GRID = (1, 2, 4, 8, 16)

SLOT_NAMES_BASE = ('Uniform_3B', 'Antithetic_3B', 'M2_s2_3B')
SLOT_NAMES_S_NONANCHOR = (
    'S_A_1p5_B0',
    'S_A_1p5_C0',
    'S_A_mid_BC',
    'S_A_extrap_C_minus_B',
    'S_B_pos_H8',
    'S_B_neg_H8',
    'S_B_pos_log_sigma0',
    'S_B_neg_log_sigma0',
    'S_B_pos_frac_active',
    'S_B_neg_frac_active',
    'S_C_ridge_u_star',
    'S_C_ridge_res_B',
    'S_C_ridge_res_C',
)
FEAT10_NAMES = (
    'h_8',
    'prob6_abs_mu_mean',
    'prob6_mu_std',
    'prob6_log_sig_mean',
    'prob6_log_sig_std',
    'prob6_frac_active',
    'prob6_log_sig_max',
    'z_rms',
    'h_8_local3x3',
    'log_sig_local3x3',
)


# ------------------------- 1. 独立 3B 紧凑码流封装与空间审计工具 -------------------------

def pack_3b(scale_q8, cand_idx, body):
    """封装独立 3B 头部（2B scale_q8 + 1B cand_idx ∈ [0, BANK_SIZE-1]），不改动已有 0B/2B 函数。"""
    s = int(scale_q8)
    k = int(cand_idx)
    if not (-32768 <= s <= 32767):
        raise ValueError(f'scale_q8 超出 int16 范围: {s}')
    if not (0 <= k < BANK_SIZE):
        raise ValueError(f'cand_idx 超出合法候选库范围 [0, {BANK_SIZE - 1}]: {k}')
    return ACTION_HDR.pack(s, k) + body


def unpack_3b(data):
    """解包 3B 头部，返回 (scale_q8, cand_idx, body) 并强制校验合法候选索引范围。"""
    if len(data) < ACTION_HDR.size:
        raise ValueError(f'3B 码流长度不足: {len(data)}')
    scale_q8, cand_idx = ACTION_HDR.unpack_from(data)
    k = int(cand_idx)
    if not (0 <= k < BANK_SIZE):
        raise ValueError(f'解包得到非法候选索引 [0, {BANK_SIZE - 1}]: {k}')
    return int(scale_q8), k, data[ACTION_HDR.size:]


def _sync_time(device=None):
    """在 CUDA 边界显式同步后读取高精度墙钟，避免异步 GPU 计时偏差。"""
    if torch.cuda.is_available():
        if device is not None and getattr(device, 'type', None) == 'cuda':
            torch.cuda.synchronize(device)
        else:
            torch.cuda.synchronize()
    return time.perf_counter()


def _rgb_to_uint8_strict(rgb):
    """统一将解码返回张量转换为严格 uint8 RGB8 张量以便显式核验像素一致性。"""
    t = rgb.detach().cpu()
    if t.dtype == torch.uint8:
        return t
    if t.is_floating_point():
        if float(t.max()) <= 1.0 + 1e-4 and float(t.min()) >= -1e-4:
            return t.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        return t.clamp(0.0, 255.0).round().to(torch.uint8)
    return t.to(torch.uint8)


def tensor_sha256(t):
    """无额外依赖的张量数值级 SHA-256（含 shape/dtype，对浮点统一规范化 -0.0 -> +0.0 以匹配 torch.equal 语义）。"""
    tc = t.detach().cpu().contiguous().clone()
    if tc.is_floating_point():
        tc = tc + 0.0  # IEEE-754: -0.0 + 0.0 == +0.0，其余非零位完全不变
    h = hashlib.sha256()
    h.update(f'{tuple(tc.shape)}|{tc.dtype}|'.encode('utf-8'))
    h.update(bytes(tc.untyped_storage()))
    return h.hexdigest()


def trace_sha256(trace):
    """对解码/编码 trace 的全部 5 项核验键（y_hat/delta/proxy/symbols/indexes）计算 SHA-256，对齐 rate.verify_trace。"""
    h = hashlib.sha256()
    for key in ('y_hat', 'delta', 'proxy'):
        h.update(tensor_sha256(trace[key]).encode('utf-8'))
    for key in ('symbols', 'indexes'):
        for item in trace[key]:
            h.update(tensor_sha256(item).encode('utf-8'))
    return h.hexdigest()


def _tv_l1(x):
    """计算 2D 张量的平均 L1 总变差（水平 + 垂直相邻差分均值）。"""
    xf = x.detach().float()
    dx = xf.diff(dim=-1).abs().mean() if xf.shape[-1] > 1 else 0.0
    dy = xf.diff(dim=-2).abs().mean() if xf.shape[-2] > 1 else 0.0
    return float(0.5 * (dx + dy))


def grid_spatial_stats(grid8, *, pre_clamp_hit_frac_8=None, is_degenerate=None):
    """记录 8×8 与上采样 32×32 的标准差、TV 平滑度、最大绝对值及裁剪前后命中率。"""
    g8 = grid8.detach().float()
    g32 = s32.expand8(g8)
    out = {
        'std_8': float(g8.std(unbiased=False)),
        'std_32': float(g32.std(unbiased=False)),
        'tv_8': _tv_l1(g8),
        'tv_32': _tv_l1(g32),
        'max_abs_8': float(g8.abs().max()),
        'max_abs_32': float(g32.abs().max()),
        'post_clamp_boundary_frac_8': float((g8.abs() >= CLAMP_VAL - 1e-6).float().mean()),
        'clamp_hit_frac_8': float((g8.abs() >= CLAMP_VAL - 1e-6).float().mean()),
    }
    if pre_clamp_hit_frac_8 is not None:
        out['pre_clamp_hit_frac_8'] = float(pre_clamp_hit_frac_8)
    if is_degenerate is not None:
        out['is_degenerate'] = bool(is_degenerate)
    return out


def resize_centered_grid(grid, size):
    """将空间控制图按旧版 align_corners=False 规则插值至目标尺寸并重新施加零均值约束。"""
    target = tuple(int(v) for v in size)
    if len(target) != 2 or min(target) < 1:
        raise ValueError(f'非法控制图目标尺寸: {target}')
    value = grid.detach().float()
    # Stored 8×8 templates were already centred when the bank was built.
    if value.shape[-2:] == target:
        return value
    return s32.expand8(value, target)


def safe_normalize_to_std32(grid8, target_std32, clamp_val=CLAMP_VAL, eps=DEGENERACY_EPS):
    """Normalize on the /16 grid (32×32 on the original 512 crops) before clamping."""
    g = free.centered(grid8.detach().float())
    cur_std32 = float(s32.expand8(g).std(unbiased=False))
    if cur_std32 < float(eps) or float(target_std32) <= 0.0:
        return torch.zeros_like(g), True, 0.0
    scaled = s33.normalize_grid8_to_up_std(g, float(target_std32))
    pre_clamp_hit = float((scaled.abs() > float(clamp_val)).float().mean())
    out = free.centered(scaled.clamp(-float(clamp_val), float(clamp_val)))
    return out, False, pre_clamp_hit


def compose_with_clamp_audit(u_base, delta_u, clamp_val=CLAMP_VAL):
    """组合 u_base + delta_u 并额外返回裁剪前越界比例（保持与 s35.compose_residual_grid8 数值完全一致）。"""
    ub = u_base.float()
    du = delta_u.float()
    is_zero = bool((du.abs().amax() == 0.0))
    pre_clamp_hit = 0.0 if is_zero else float(((ub + du).abs() > float(clamp_val)).float().mean())
    out = s35.compose_residual_grid8(ub, du, clamp_val=clamp_val)
    return out, pre_clamp_hit


def count_effective_unique_grids(grids_16, tol=1e-5):
    """统计单图 16 张候选地图中实际两两互异的有效候选数及除 k=0 外的退化全零槽位。"""
    kept = []
    dup_pairs = []
    deg_nonzero_slots = []
    for k in range(len(grids_16)):
        g = grids_16[k].detach().float()
        if k > 0 and float(g.abs().max()) < DEGENERACY_EPS:
            deg_nonzero_slots.append(int(k))
        is_dup = False
        for prev_k, prev_g in kept:
            if float((g - prev_g).pow(2).mean().sqrt()) <= tol:
                dup_pairs.append([int(prev_k), int(k)])
                is_dup = True
                break
        if not is_dup:
            kept.append((k, g))
    return {
        'effective_unique_candidates': int(len(kept)),
        'duplicate_slot_pairs': dup_pairs,
        'degenerate_non_k0_slots': deg_nonzero_slots,
    }


def extract_shared_prior_features_10ch(h, z, prob6):
    """仅从 float32 共享先验 (h, z, prob6) 提取 10 通道 8×8 空间特征（拟合与解码严格同一数值路径）。"""
    h_f = h.detach().float()
    z_f = z.detach().float()
    p6 = prob6.detach().float()
    grid_hw = z_f.shape[-2:]
    h_8 = F.adaptive_avg_pool2d(h_f, grid_hw)
    if p6.shape[-2:] != grid_hw:
        p6 = F.adaptive_avg_pool2d(p6, grid_hw)
    z_rms = z_f.pow(2).mean(dim=1, keepdim=True).sqrt()
    h_8_loc = F.avg_pool2d(h_8, kernel_size=3, stride=1, padding=1)
    log_sig_loc = F.avg_pool2d(p6[:, 2:3], kernel_size=3, stride=1, padding=1)
    return torch.cat((h_8, p6, z_rms, h_8_loc, log_sig_loc), dim=1)


# ------------------------- 2. Phase 1 候选库构建、序列化与强校验加载 -------------------------

def _load_phase1_teachers_strict(phase1_dir):
    """严格读取 Phase 1 的 8 图轨迹张量与真实 2B RD，禁止混入非 Phase 1 数据。"""
    phase1_dir = Path(phase1_dir)
    sum_path = phase1_dir / 'summary.json'
    raw_path = phase1_dir / 'trajectories_raw.json'
    t_dir = phase1_dir / 'trajectories_tensors'
    if not (sum_path.is_file() and raw_path.is_file() and t_dir.is_dir()):
        raise FileNotFoundError(f'Phase 1 目录不完整: {phase1_dir}')
    p1_sum = json.loads(sum_path.read_text())
    if p1_sum.get('protocol', {}).get('phase') != 'phase1':
        raise RuntimeError(f'拒绝使用非 phase1 目录提炼候选库: {p1_sum.get("protocol", {}).get("phase")}')
    max_rounds = int(p1_sum['protocol']['max_rounds'])
    tmax = f'T{max_rounds}'
    p1_raw = json.loads(raw_path.read_text())
    rows = p1_raw['rows']
    if len(rows) != 8:
        raise RuntimeError(f'第一轮 36B 严格要求 Phase 1 为 8 张图，实际收到 {len(rows)} 张')

    items = []
    for idx, row in enumerate(rows):
        name = row['image']
        t_path = t_dir / f'img_{idx:02d}_{Path(name).stem}.pt'
        if not t_path.is_file():
            raise FileNotFoundError(f'缺少 Phase 1 张量文件: {t_path}')
        pt = torch.load(t_path, map_location='cpu', weights_only=True)
        if pt.get('image') != name:
            raise RuntimeError(f'张量图像名不匹配: {pt.get("image")} != {name}')
        arm_rds = {arm: float(row[f'{arm}_{tmax}']['rd_stream_total']) for arm in ('A', 'B', 'C')}
        best_arm = min(('A', 'B', 'C'), key=lambda a: arm_rds[a])
        u_star = free.centered(pt['arms'][best_arm]['u_final'].float())
        u_init_best = pt['arms'][best_arm]['u_init'].float()
        u_b0 = pt['arms']['B']['u_init'].float()
        u_c0 = pt['arms']['C']['u_init'].float()
        cp = pt['causal_priors']
        items.append({
            'idx': idx,
            'name': name,
            'crop_meta': pt['crop_meta'],
            'best_arm': best_arm,
            'arm_rds': arm_rds,
            'u_star': u_star,
            'u_init_best': u_init_best,
            'u_b0': u_b0,
            'u_c0': u_c0,
            'h': cp['h'].float(),
            'z': cp['z'].float(),
            'prob6': cp['prob6'].float(),
            'abs_std32': float(s32.expand8(u_star).std(unbiased=False)),
            'rel_delta_std32': float(s32.expand8(u_star - u_init_best).std(unbiased=False)),
        })
    return items, p1_sum


def _fit_closed_form_ridge(X_std, y_vec, ridge_lambda):
    """在标准化特征 X_std [N_cells, D] 上拟合带无惩罚截距的闭式 Ridge 回归（float64 求解，float32 保存）。"""
    X64 = X_std.double()
    y64 = y_vec.double()
    x_mean = X64.mean(dim=0, keepdim=True)
    y_mean = y64.mean()
    Xc = X64 - x_mean
    yc = y64 - y_mean
    d = Xc.shape[1]
    gram = Xc.T @ Xc + float(ridge_lambda) * torch.eye(d, dtype=torch.float64)
    rhs = Xc.T @ yc
    w64 = torch.linalg.solve(gram, rhs)
    b64 = y_mean - (x_mean.squeeze(0) @ w64)
    pred = X64 @ w64 + b64
    ss_res = float(((y64 - pred) ** 2).sum())
    ss_tot = float(((y64 - y_mean) ** 2).sum())
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return w64.float(), float(b64), r2


def _count_distinct_templates(templates_13, deg_flags, tol=1e-5):
    """统计 13 个非锚点模板中非退化且两两互异的有效模板数，并列出重复对。"""
    kept = []
    dup_pairs = []
    for i, (tpl, is_deg) in enumerate(zip(templates_13, deg_flags, strict=True)):
        if is_deg:
            continue
        is_dup = False
        for j, prev in kept:
            if float((tpl - prev).pow(2).mean().sqrt()) <= tol:
                dup_pairs.append([j + 3, i + 3])
                is_dup = True
                break
        if not is_dup:
            kept.append((i, tpl))
    return len(kept), dup_pairs


def build_and_save_banks(args, out_bank_dir, phase2_image_names):
    """严格仅基于 Phase 1（8 图）构建并落盘 bank_R.pt / bank_P.pt / bank_S.pt 及 bank_manifest.json。"""
    out_bank_dir = Path(out_bank_dir)
    out_bank_dir.mkdir(parents=True, exist_ok=True)
    p1_items, _ = _load_phase1_teachers_strict(args.phase1_dir)
    p1_names = [it['name'] for it in p1_items]
    overlap = sorted(set(p1_names) & set(phase2_image_names))
    if overlap:
        raise RuntimeError(f'严重泄漏：Phase 1 与 Phase 2 图像存在重叠: {overlap}')

    abs_std32_list = [it['abs_std32'] for it in p1_items]
    rel_std32_list = [it['rel_delta_std32'] for it in p1_items]
    sigma_med = float(statistics.median(abs_std32_list))
    rel_delta_std32_med = float(statistics.median(rel_std32_list))
    best_arm_counts = {a: sum(1 for it in p1_items if it['best_arm'] == a) for a in ('A', 'B', 'C')}
    if sigma_med < DEGENERACY_EPS:
        raise RuntimeError(f'Phase 1 绝对标准差中位数异常退化: {sigma_med}')

    ckpt_anti_sha = base.sha256(args.ckpt_antithetic)
    ckpt_m2_sha = base.sha256(args.ckpt_m2)
    ckpt_m2_json = args.ckpt_m2.with_suffix('.json')
    if not ckpt_m2_json.is_file():
        raise FileNotFoundError(f'缺少 M2 配套配置 JSON: {ckpt_m2_json}')
    ckpt_m2_json_sha = base.sha256(ckpt_m2_json)
    p1_dir = Path(args.phase1_dir)
    phase1_source_hashes = {
        'summary.json': base.sha256(p1_dir / 'summary.json'),
        'trajectories_raw.json': base.sha256(p1_dir / 'trajectories_raw.json'),
        'trajectories_tensors': {
            f'img_{it["idx"]:02d}_{Path(it["name"]).stem}.pt': base.sha256(
                p1_dir / 'trajectories_tensors' / f'img_{it["idx"]:02d}_{Path(it["name"]).stem}.pt'
            )
            for it in p1_items
        },
    }
    common_meta = {
        'protocol_version': PROTOCOL_VERSION,
        'bank_size': BANK_SIZE,
        'phase1_dir': str(args.phase1_dir),
        'phase1_images': p1_names,
        'phase1_source_hashes': phase1_source_hashes,
        'n_phase1_independent_images': len(p1_items),
        'sigma_med_abs_u_star': sigma_med,
        'sigma_abs_per_image': {it['name']: it['abs_std32'] for it in p1_items},
        'rel_delta_std32_med_recorded_only': rel_delta_std32_med,
        'rel_delta_std32_per_image': {it['name']: it['rel_delta_std32'] for it in p1_items},
        'phase1_best_arm_per_image': {it['name']: it['best_arm'] for it in p1_items},
        'phase1_best_arm_counts': best_arm_counts,
        'clamp_val': CLAMP_VAL,
        'degeneracy_eps': DEGENERACY_EPS,
        'ckpt_antithetic': str(args.ckpt_antithetic),
        'ckpt_antithetic_sha256': ckpt_anti_sha,
        'ckpt_m2': str(args.ckpt_m2),
        'ckpt_m2_sha256': ckpt_m2_sha,
        'ckpt_m2_json': str(ckpt_m2_json),
        'ckpt_m2_json_sha256': ckpt_m2_json_sha,
        'seed': int(args.seed),
        'r_bank_seed_formula': 'args.seed + 36000 + slot_k (pre-locked)',
    }

    # --- 1) Bank R：共享固定随机库（13 张与目标图完全无关的固定随机种子 8×8 零均值模板） ---
    r_templates = []
    r_deg = []
    r_slot_stats = []
    r_slot_names = list(SLOT_NAMES_BASE)
    for k in range(3, BANK_SIZE):
        rng = torch.Generator().manual_seed(int(args.seed) + 36000 + k)
        raw = torch.randn((1, 1, 8, 8), generator=rng, dtype=torch.float32)
        tpl, is_deg, pre_hit = safe_normalize_to_std32(raw, sigma_med)
        r_templates.append(tpl)
        r_deg.append(is_deg)
        r_slot_names.append(f'R_rand_{k:02d}')
        st = grid_spatial_stats(tpl, pre_clamp_hit_frac_8=pre_hit, is_degenerate=is_deg)
        st['target_std32_rel_err'] = float((st['std_32'] - sigma_med) / sigma_med) if not is_deg else -1.0
        r_slot_stats.append({'slot': k, 'name': r_slot_names[-1], **st})
    r_distinct, r_dups = _count_distinct_templates(r_templates, r_deg)
    bank_r_obj = {
        **common_meta,
        'bank_type': 'R',
        'slot_names': r_slot_names,
        'templates_13': torch.stack(r_templates, dim=0),  # [13, 1, 1, 8, 8] float32
        'degenerate_flags_13': r_deg,
        'nonanchor_slot_stats': r_slot_stats,
        'effective_unique_candidates': int(3 + r_distinct),
        'duplicate_slot_pairs': r_dups,
    }

    # --- 2) Bank P：Phase 1 8 图教师终图 u* 的确定性 SVD/PCA 结构库（mean + ±PC1..PC6） ---
    X_u = torch.stack([it['u_star'].reshape(64) for it in p1_items], dim=0).double()  # [8, 64]
    mu_vec = X_u.mean(dim=0)
    mu_grid = free.centered(mu_vec.float().reshape(1, 1, 8, 8))
    Xc = X_u - mu_vec.unsqueeze(0)
    _, S_sv, Vt = torch.linalg.svd(Xc, full_matrices=False)
    sv_list = [float(x) for x in S_sv.tolist()]
    var_tot = float((S_sv ** 2).sum())
    evr_list = [float((x ** 2) / var_tot) if var_tot > 1e-18 else 0.0 for x in S_sv.tolist()]
    rank_eff = int(sum(1 for x in sv_list if x > DEGENERACY_EPS))

    p_templates = []
    p_deg = []
    p_slot_stats = []
    p_slot_names = list(SLOT_NAMES_BASE)

    # k=3: 教师均值图
    mu_tpl, mu_deg, mu_pre = safe_normalize_to_std32(mu_grid, sigma_med)
    p_templates.append(mu_tpl)
    p_deg.append(mu_deg)
    p_slot_names.append('P_mean')
    mu_st = grid_spatial_stats(mu_tpl, pre_clamp_hit_frac_8=mu_pre, is_degenerate=mu_deg)
    mu_st['target_std32_rel_err'] = float((mu_st['std_32'] - sigma_med) / sigma_med) if not mu_deg else -1.0
    p_slot_stats.append({
        'slot': 3, 'name': 'P_mean', 'raw_std32': float(s32.expand8(mu_grid).std(unbiased=False)),
        **mu_st,
    })

    # k=4..15: ±PC1 .. ±PC6（固定确定性符号约定：最大绝对值元素严格为正）
    for j in range(6):
        if j < Vt.shape[0] and sv_list[j] >= DEGENERACY_EPS:
            v = Vt[j].clone()
            max_idx = int(torch.argmax(v.abs()))
            if float(v[max_idx]) < 0.0:
                v = -v
            v_grid = free.centered(v.float().reshape(1, 1, 8, 8))
            pos_tpl, pos_deg, pos_pre = safe_normalize_to_std32(v_grid, sigma_med)
            neg_tpl, neg_deg, neg_pre = safe_normalize_to_std32(-v_grid, sigma_med)
        else:
            pos_tpl, pos_deg, pos_pre = torch.zeros((1, 1, 8, 8), dtype=torch.float32), True, 0.0
            neg_tpl, neg_deg, neg_pre = torch.zeros((1, 1, 8, 8), dtype=torch.float32), True, 0.0

        for sign_lbl, tpl, is_deg, pre_hit in (
            (f'P_pos_PC{j+1}', pos_tpl, pos_deg, pos_pre),
            (f'P_neg_PC{j+1}', neg_tpl, neg_deg, neg_pre),
        ):
            slot = 3 + len(p_templates)
            p_templates.append(tpl)
            p_deg.append(is_deg)
            p_slot_names.append(sign_lbl)
            st = grid_spatial_stats(tpl, pre_clamp_hit_frac_8=pre_hit, is_degenerate=is_deg)
            st['target_std32_rel_err'] = float((st['std_32'] - sigma_med) / sigma_med) if not is_deg else -1.0
            p_slot_stats.append({
                'slot': slot, 'name': sign_lbl,
                'singular_value': sv_list[j] if j < len(sv_list) else 0.0,
                'explained_variance_ratio': evr_list[j] if j < len(evr_list) else 0.0,
                **st,
            })

    p_distinct, p_dups = _count_distinct_templates(p_templates, p_deg)
    bank_p_obj = {
        **common_meta,
        'bank_type': 'P',
        'slot_names': p_slot_names,
        'templates_13': torch.stack(p_templates, dim=0),
        'degenerate_flags_13': p_deg,
        'nonanchor_slot_stats': p_slot_stats,
        'pca_diagnostics': {
            'n_samples_images': len(p1_items),
            'max_theoretical_rank': len(p1_items) - 1,
            'effective_rank': rank_eff,
            'singular_values': sv_list,
            'explained_variance_ratio': evr_list,
            'cum_explained_variance_top6': float(sum(evr_list[:6])),
            'degenerate_slots': [3 + i for i, d in enumerate(p_deg) if d],
        },
        'effective_unique_candidates': int(3 + p_distinct),
        'duplicate_slot_pairs': p_dups,
    }

    # --- 3) Bank S：共享先验条件库（S-A 零拟合调制 + S-B 零拟合先验场 + S-C 仅 Phase 1 闭式 Ridge） ---
    feat_list = [extract_shared_prior_features_10ch(it['h'], it['z'], it['prob6']) for it in p1_items]
    F_all = torch.cat(feat_list, dim=0)  # [8, 10, 8, 8]
    feat_mean = F_all.mean(dim=(0, 2, 3), keepdim=True).float()
    feat_std = F_all.std(dim=(0, 2, 3), unbiased=False, keepdim=True).clamp(min=1e-6).float()
    F_std = ((F_all - feat_mean) / feat_std).clamp(-10.0, 10.0)
    X_ridge = F_std.permute(0, 2, 3, 1).reshape(-1, len(FEAT10_NAMES))  # [512, 10] from 8 independent images

    targets = {
        't_A_u_star': torch.cat([it['u_star'] for it in p1_items], dim=0).reshape(-1),
        't_B_res_B0': torch.cat([it['u_star'] - it['u_b0'] for it in p1_items], dim=0).reshape(-1),
        't_C_res_C0': torch.cat([it['u_star'] - it['u_c0'] for it in p1_items], dim=0).reshape(-1),
    }
    ridge_models = {}
    ridge_diag = {
        'ridge_lambda_prelocked': float(args.ridge_lambda),
        'n_independent_train_images': len(p1_items),
        'n_spatial_cells_pooled_not_independent': int(X_ridge.shape[0]),
        'feature_names': list(FEAT10_NAMES),
        'targets': {},
    }
    for t_name, y_vec in targets.items():
        w, b, r2 = _fit_closed_form_ridge(X_ridge, y_vec, args.ridge_lambda)
        pred_all = (X_ridge @ w + b).reshape(len(p1_items), 1, 8, 8)
        pred_stds = []
        pred_pre_clamps = []
        pred_post_clamps = []
        for idx, it in enumerate(p1_items):
            p_grid = pred_all[idx:idx + 1]
            if t_name == 't_A_u_star':
                comp, pre_hit = compose_with_clamp_audit(torch.zeros_like(p_grid), p_grid, clamp_val=CLAMP_VAL)
            elif t_name == 't_B_res_B0':
                comp, pre_hit = compose_with_clamp_audit(it['u_b0'], p_grid, clamp_val=CLAMP_VAL)
            else:
                comp, pre_hit = compose_with_clamp_audit(it['u_c0'], p_grid, clamp_val=CLAMP_VAL)
            st = grid_spatial_stats(comp, pre_clamp_hit_frac_8=pre_hit)
            pred_stds.append(st['std_32'])
            pred_pre_clamps.append(pre_hit)
            pred_post_clamps.append(st['post_clamp_boundary_frac_8'])
        ridge_models[t_name] = {'w': w, 'b': float(b)}
        ridge_diag['targets'][t_name] = {
            'phase1_cell_r2_exploratory': float(r2),
            'weight_l2_norm': float(w.norm()),
            'bias': float(b),
            'phase1_mean_composed_std32': float(statistics.mean(pred_stds)),
            'phase1_mean_pre_clamp_hit_frac_8': float(statistics.mean(pred_pre_clamps)),
            'phase1_mean_post_clamp_boundary_frac_8': float(statistics.mean(pred_post_clamps)),
        }

    bank_s_obj = {
        **common_meta,
        'bank_type': 'S',
        'slot_names': [*SLOT_NAMES_BASE, *SLOT_NAMES_S_NONANCHOR],
        'feat10_names': list(FEAT10_NAMES),
        'feat_mean': feat_mean.cpu(),
        'feat_std': feat_std.cpu(),
        'ridge_lambda': float(args.ridge_lambda),
        'ridge_models': ridge_models,
        'ridge_diagnostics': ridge_diag,
        'effective_unique_candidates': BANK_SIZE,  # 动态先验库实际有效数在每图评估时实时统计
    }

    paths = {}
    shas = {}
    for b_key, obj in (('R', bank_r_obj), ('P', bank_p_obj), ('S', bank_s_obj)):
        bp = out_bank_dir / f'bank_{b_key}.pt'
        s34.atomic_torch_save(obj, bp)
        paths[b_key] = str(bp)
        shas[b_key] = base.sha256(bp)

    manifest = {
        'protocol_version': PROTOCOL_VERSION,
        'prelocked_primary_bank': PRELOCKED_PRIMARY_BANK,
        'bank_size': BANK_SIZE,
        'phase1_dir': str(args.phase1_dir),
        'phase1_images': p1_names,
        'phase1_source_hashes': phase1_source_hashes,
        'n_phase1_independent_images': len(p1_items),
        'sigma_med_abs_u_star': sigma_med,
        'rel_delta_std32_med_recorded_only': rel_delta_std32_med,
        'phase1_best_arm_counts': best_arm_counts,
        'ridge_lambda': float(args.ridge_lambda),
        'seed': int(args.seed),
        'r_bank_seed_formula': 'args.seed + 36000 + slot_k (pre-locked)',
        'ckpt_antithetic': str(args.ckpt_antithetic),
        'ckpt_antithetic_sha256': ckpt_anti_sha,
        'ckpt_m2': str(args.ckpt_m2),
        'ckpt_m2_sha256': ckpt_m2_sha,
        'ckpt_m2_json': str(ckpt_m2_json),
        'ckpt_m2_json_sha256': ckpt_m2_json_sha,
        'banks': {
            b_key: {
                'path': paths[b_key],
                'sha256': shas[b_key],
                'nominal_unique_candidates': int(obj['effective_unique_candidates']),
                'effective_unique_candidates': int(obj['effective_unique_candidates']),
            }
            for b_key, obj in (('R', bank_r_obj), ('P', bank_p_obj), ('S', bank_s_obj))
        },
        'r_nonanchor_slot_stats': r_slot_stats,
        'p_nonanchor_slot_stats': p_slot_stats,
        'pca_diagnostics': bank_p_obj['pca_diagnostics'],
        'ridge_diagnostics': ridge_diag,
    }
    manifest_path = out_bank_dir / 'bank_manifest.json'
    s31.save_atomic(manifest_path, manifest)
    return manifest_path, manifest


class StructuredActionBank:
    """编解码共享的结构化动作库运行时封装：严格通过 SHA-256 重载，解码端仅访问 (cand_idx, h, z, mu0, sigma0)。"""

    def __init__(self, bank_obj, *, base_net, m2_head, device, scale_min=0.11):
        self.bank_type = str(bank_obj['bank_type'])
        self.bank_obj = bank_obj
        self.slot_names = list(bank_obj['slot_names'])
        self.sigma_med = float(bank_obj['sigma_med_abs_u_star'])
        self.clamp_val = float(bank_obj.get('clamp_val', CLAMP_VAL))
        self.scale_min = float(scale_min)
        self.device = device
        self.base_net = base_net.to(device).requires_grad_(False).eval()
        self.m2_head = m2_head.to(device).requires_grad_(False).eval()

        if self.bank_type in ('R', 'P'):
            self.templates_13 = bank_obj['templates_13'].to(device=device, dtype=torch.float32)
        elif self.bank_type == 'S':
            self.feat_mean = bank_obj['feat_mean'].to(device=device, dtype=torch.float32)
            self.feat_std = bank_obj['feat_std'].to(device=device, dtype=torch.float32)
            self.ridge_models = {
                k: {'w': v['w'].to(device=device, dtype=torch.float32), 'b': float(v['b'])}
                for k, v in bank_obj['ridge_models'].items()
            }
        else:
            raise ValueError(f'未知候选库类型: {self.bank_type}')

    @classmethod
    def load(cls, bank_type, manifest_path, *, device, scale_min=0.11, base_net=None, m2_head=None):
        """从磁盘严格校验 SHA-256 后加载指定候选库及对应冻结底座权重。"""
        manifest = json.loads(Path(manifest_path).read_text())
        if manifest.get('protocol_version') != PROTOCOL_VERSION:
            raise RuntimeError(f'候选库协议版本不符: {manifest.get("protocol_version")}')
        b_info = manifest['banks'][bank_type]
        b_path = Path(b_info['path'])
        if base.sha256(b_path) != b_info['sha256']:
            raise RuntimeError(f'候选库文件 SHA-256 校验失败: {b_path}')
        bank_obj = torch.load(b_path, map_location='cpu', weights_only=True)
        if bank_obj.get('bank_type') != bank_type:
            raise RuntimeError(f'候选库类型不符: {bank_obj.get("bank_type")} != {bank_type}')

        ckpt_anti = Path(manifest['ckpt_antithetic'])
        ckpt_m2 = Path(manifest['ckpt_m2'])
        ckpt_m2_json = ckpt_m2.with_suffix('.json')
        if base.sha256(ckpt_anti) != manifest['ckpt_antithetic_sha256']:
            raise RuntimeError(f'Antithetic 权重 SHA-256 不符: {ckpt_anti}')
        if base.sha256(ckpt_m2) != manifest['ckpt_m2_sha256']:
            raise RuntimeError(f'M2 权重 SHA-256 不符: {ckpt_m2}')
        if base.sha256(ckpt_m2_json) != manifest['ckpt_m2_json_sha256']:
            raise RuntimeError(f'M2 配置 JSON SHA-256 不符: {ckpt_m2_json}')

        if m2_head is None:
            m2_head = s35.reload_deployment(ckpt_m2, device).requires_grad_(False).eval()
        if base_net is None:
            from safetensors.torch import load_file
            cfg_m2 = json.loads(ckpt_m2_json.read_text())
            base_net = s31.GainHead(cfg_m2['semantic_channels'], **cfg_m2['base']).to(device)
            base_net.load_state_dict(load_file(ckpt_anti), strict=True)
            base_net = base_net.requires_grad_(False).eval()
        for k, v in base_net.state_dict().items():
            if not torch.equal(v.cpu(), m2_head.base_net.state_dict()[k].cpu()):
                raise RuntimeError(f'重载校验失败: base_net.{k} 与 M2 内置 base_net 不一致')
        return cls(bank_obj, base_net=base_net, m2_head=m2_head, device=device, scale_min=scale_min)

    @torch.no_grad()
    def _predict_ridge_grid8(self, key, h, z, prob6):
        feat10 = extract_shared_prior_features_10ch(h, z, prob6)
        f_std = ((feat10 - self.feat_mean) / self.feat_std).clamp(-10.0, 10.0)
        w = self.ridge_models[key]['w'].view(1, -1, 1, 1)
        b = self.ridge_models[key]['b']
        return (f_std * w).sum(dim=1, keepdim=True) + b

    @torch.no_grad()
    def compute_grid8_with_audit(self, cand_idx, h, z, mu0=None, sigma0=None, prob6=None):
        """生成 8×8 候选量化图并返回 (grid8, pre_clamp_hit_frac_8, is_degenerate)。"""
        k = int(cand_idx)
        if not (0 <= k < BANK_SIZE):
            raise ValueError(f'cand_idx 越界: {k}')
        if k == 0:
            return torch.zeros((h.shape[0], 1, *z.shape[-2:]), device=h.device, dtype=torch.float32), 0.0, False
        if k == 1:
            return s32b.head_grid8(self.base_net, h, z, 'hz').detach().float(), 0.0, False
        if k == 2:
            if prob6 is None:
                prob6 = s35.extract_prob_summary_6ch(mu0, sigma0, grid_hw=z.shape[-2:], scale_min=self.scale_min)
            return self.m2_head.forward_grid8(h, z, mu0=mu0, sigma0=sigma0, prob6=prob6).detach().float(), 0.0, False

        if self.bank_type in ('R', 'P'):
            tpl = self.templates_13[k - 3].to(device=h.device, dtype=torch.float32)
            tpl = resize_centered_grid(tpl, z.shape[-2:])
            st_meta = self.bank_obj['nonanchor_slot_stats'][k - 3]
            return (
                tpl.expand(h.shape[0], -1, -1, -1).contiguous(),
                float(st_meta.get('pre_clamp_hit_frac_8', 0.0)),
                bool(st_meta.get('is_degenerate', False)),
            )

        # Bank S: 共享先验条件候选（k=3..15）
        if prob6 is None:
            if mu0 is None or sigma0 is None:
                raise RuntimeError('Bank S 解码缺少因果 (mu0, sigma0)')
            prob6 = s35.extract_prob_summary_6ch(mu0, sigma0, grid_hw=z.shape[-2:], scale_min=self.scale_min)
        u_b0 = s32b.head_grid8(self.base_net, h, z, 'hz').detach().float()
        u_c0 = self.m2_head.forward_grid8(h, z, mu0=mu0, sigma0=sigma0, prob6=prob6).detach().float()
        zeros = torch.zeros_like(u_b0)

        # S-A：零拟合锚点多尺度与互补组合（k=3..6）
        if k == 3:
            g, pre = compose_with_clamp_audit(zeros, 1.5 * u_b0, clamp_val=self.clamp_val)
            return g, pre, bool(float(g.abs().max()) < DEGENERACY_EPS)
        if k == 4:
            g, pre = compose_with_clamp_audit(zeros, 1.5 * u_c0, clamp_val=self.clamp_val)
            return g, pre, bool(float(g.abs().max()) < DEGENERACY_EPS)
        if k == 5:
            g, pre = compose_with_clamp_audit(zeros, 0.5 * (u_b0 + u_c0), clamp_val=self.clamp_val)
            return g, pre, bool(float(g.abs().max()) < DEGENERACY_EPS)
        if k == 6:
            g, pre = compose_with_clamp_audit(u_c0, u_c0 - u_b0, clamp_val=self.clamp_val)
            return g, pre, bool(float(g.abs().max()) < DEGENERACY_EPS)

        # S-B：零拟合共享物理先验正负场（k=7..12，归一化至 Phase 1 sigma_med）
        if k in (7, 8):
            field = F.adaptive_avg_pool2d(h.detach().float(), z.shape[-2:])
            g, is_deg, pre = safe_normalize_to_std32(field if k == 7 else -field, self.sigma_med, clamp_val=self.clamp_val)
            return g, pre, is_deg
        if k in (9, 10):
            field = prob6[:, 2:3].detach().float()
            g, is_deg, pre = safe_normalize_to_std32(field if k == 9 else -field, self.sigma_med, clamp_val=self.clamp_val)
            return g, pre, is_deg
        if k in (11, 12):
            field = prob6[:, 4:5].detach().float()
            g, is_deg, pre = safe_normalize_to_std32(field if k == 11 else -field, self.sigma_med, clamp_val=self.clamp_val)
            return g, pre, is_deg

        # S-C：Phase 1 闭式 Ridge（明确目标 t_A=u*, t_B=u*-u_B0, t_C=u*-u_C0）
        if k == 13:
            pred = self._predict_ridge_grid8('t_A_u_star', h, z, prob6)
            g, pre = compose_with_clamp_audit(zeros, pred, clamp_val=self.clamp_val)
            return g, pre, bool(float(g.abs().max()) < DEGENERACY_EPS)
        if k == 14:
            pred = self._predict_ridge_grid8('t_B_res_B0', h, z, prob6)
            g, pre = compose_with_clamp_audit(u_b0, pred, clamp_val=self.clamp_val)
            return g, pre, bool(float(g.abs().max()) < DEGENERACY_EPS)
        if k == 15:
            pred = self._predict_ridge_grid8('t_C_res_C0', h, z, prob6)
            g, pre = compose_with_clamp_audit(u_c0, pred, clamp_val=self.clamp_val)
            return g, pre, bool(float(g.abs().max()) < DEGENERACY_EPS)
        raise ValueError(f'未处理的 Bank S 索引: {k}')

    @torch.no_grad()
    def compute_grid8(self, cand_idx, h, z, mu0=None, sigma0=None, prob6=None):
        """生成 8×8 候选量化图（严格仅依赖共享先验与候选索引）。"""
        return self.compute_grid8_with_audit(cand_idx, h, z, mu0=mu0, sigma0=sigma0, prob6=prob6)[0]

    def make_control(self, cand_idx):
        """返回供 CausalPriorAllocation 调用的 32×32 量化偏移控制器，构造时即校验合法索引并保留 k=1/2 精确部署路径。"""
        k = int(cand_idx)
        if not (0 <= k < BANK_SIZE):
            raise ValueError(f'make_control 收到非法候选索引 [0, {BANK_SIZE - 1}]: {k}')

        @torch.no_grad()
        def _control(h, z, mu0=None, sigma0=None):
            if k == 0:
                return torch.zeros_like(h.float())
            # Both deploy heads already return centred /16 offsets. Another mean
            # subtraction here can flip quantization decisions at rounding ties.
            if k == 1:
                return self.base_net(h, z, 'hz')
            if k == 2:
                return self.m2_head(h, z, mu0=mu0, sigma0=sigma0)
            grid = self.compute_grid8(k, h, z, mu0=mu0, sigma0=sigma0)
            return s32.expand8(grid, h.shape[-2:])

        return _control


# ------------------------- 3. 真实 3B 编解码评估与独立解码器比特级回环 -------------------------

@torch.no_grad()
def independent_decode_3b(bin_path, bank_type, manifest_path, *, model, codec, lut, device):
    """独立解码器回环函数：不接收原图、FD64 或任何外部量化图，仅凭 .bin 与 SHA-256 校验后的候选库完成解码。"""
    t0 = _sync_time(device)
    reloaded_bank = StructuredActionBank.load(
        bank_type, manifest_path, device=device,
        scale_min=float(getattr(codec.gaussian_encoder, 'scale_min', 0.11)),
    )
    raw = Path(bin_path).read_bytes()
    scale_q8, cand_idx, body = unpack_3b(raw)
    control = reloaded_bank.make_control(cand_idx)
    dec_alloc = s35.CausalPriorAllocation(codec, lut, control, scale_q8)
    with dec_alloc.attach():
        rgb_dec = model.decode(stream=body)
    elapsed = _sync_time(device) - t0
    return {
        'scale_q8': scale_q8,
        'cand_idx': cand_idx,
        'bin_bytes': len(raw),
        'rgb': rgb_dec,
        'rgb_dtype': str(rgb_dec.dtype),
        'trace': dec_alloc.prior.trace,
        'offset_32': dec_alloc.offset.detach().float().cpu(),
        'independent_decode_sec': float(elapsed),
    }


@torch.no_grad()
def measure_bank_compact_3b(args, exp, bank, cand_idx, label, *, uniform_cache,
                            save_bin_path=None, run_independent_verify=False, manifest_path=None):
    """真实 3B 协议编码、码率匹配、内部回环、完整搜索耗时统计与可选独立重载解码验证。"""
    dev = exp.ref.device
    control = bank.make_control(cand_idx)

    def encode_fn(scale):
        alloc = s35.CausalPriorAllocation(exp.codec, exp.lut, control, scale)
        body = exp.encode_body(alloc)
        return pack_3b(scale, cand_idx, body), alloc.prior.trace

    t_enc0 = _sync_time(dev)
    scale, (expected,), trials = rate.match_bytes(lambda s: encode_fn(s)[:1], exp.target)
    data, trace = encode_fn(scale)
    if expected != data:
        raise RuntimeError(f'{label}: 重复 3B 编码结果不一致')
    encode_wall_sec = float(_sync_time(dev) - t_enc0)

    bin_path = Path(save_bin_path) if save_bin_path is not None else (exp.out / f'{label}.bin')
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path.write_bytes(data)

    t_dec0 = _sync_time(dev)
    parsed_scale, parsed_idx, body = unpack_3b(bin_path.read_bytes())
    if parsed_scale != scale or parsed_idx != int(cand_idx):
        raise RuntimeError(f'{label}: 3B 头回读不一致 ({parsed_scale},{parsed_idx}) vs ({scale},{cand_idx})')
    dec_alloc = s35.CausalPriorAllocation(exp.codec, exp.lut, control, parsed_scale)
    with dec_alloc.attach():
        rgb = exp.model.decode(stream=body)
    decode_wall_sec = float(_sync_time(dev) - t_dec0)
    rate.verify_trace(trace, dec_alloc.prior.trace)

    t_met0 = _sync_time(dev)
    row = exp.score(rgb, body, 3)
    row.update(s32.stream_rd(args, row))
    metric_wall_sec = float(_sync_time(dev) - t_met0)
    cand_search_wall_sec = float(encode_wall_sec + decode_wall_sec + metric_wall_sec)

    if bin_path.stat().st_size != row['actual_bytes']:
        raise RuntimeError(f'{label}: 落盘 3B 文件长度不符 ({bin_path.stat().st_size} != {row["actual_bytes"]})')

    indep_verified = False
    verification_wall_sec = 0.0
    if run_independent_verify:
        if manifest_path is None:
            raise ValueError('run_independent_verify=True 必须提供 manifest_path')
        ind = independent_decode_3b(
            bin_path, bank.bank_type, manifest_path,
            model=exp.model, codec=exp.codec, lut=exp.lut, device=dev,
        )
        if ind['bin_bytes'] != row['actual_bytes']:
            raise RuntimeError(f'{label}: 独立解码文件字节数不符')
        if ind['scale_q8'] != scale or ind['cand_idx'] != int(cand_idx):
            raise RuntimeError(f'{label}: 独立解码 3B 头不符')
        rate.verify_trace(trace, ind['trace'])
        if not torch.equal(rgb, ind['rgb']):
            raise RuntimeError(f'{label}: 独立重载解码器原始张量不一致 (dtype={rgb.dtype})！')
        if not torch.equal(_rgb_to_uint8_strict(rgb), _rgb_to_uint8_strict(ind['rgb'])):
            raise RuntimeError(f'{label}: 独立重载解码器 uint8 RGB8 像素不一致！')
        indep_verified = True
        verification_wall_sec = float(ind['independent_decode_sec'])

    if save_bin_path is None and bin_path.is_file():
        bin_path.unlink()

    delta = trace['delta'].float()
    if scale not in uniform_cache:
        uniform_cache[scale] = exp.encode('uniform', None, scale)[1]
    ref_trace = uniform_cache[scale]
    sym_changed = sum(int((a != b).sum()) for a, b in zip(trace['symbols'], ref_trace['symbols'], strict=True))
    sym_total = sum(a.numel() for a in trace['symbols'])

    row.update(
        cand_idx=int(cand_idx),
        slot_name=bank.slot_names[int(cand_idx)],
        scale_q8=int(scale),
        overhead=3,
        trials=int(trials),
        roundtrip_exact=True,
        rgb_dtype=str(rgb.dtype),
        independent_verified=bool(indep_verified),
        verification_wall_sec=verification_wall_sec,
        independent_decode_sec=verification_wall_sec,
        encode_wall_sec=encode_wall_sec,
        decode_wall_sec=decode_wall_sec,
        metric_wall_sec=metric_wall_sec,
        cand_search_wall_sec=cand_search_wall_sec,
        effective_std=float(delta.log2().std(unbiased=False)),
        levels=int(delta.unique().numel()),
        active=float((delta != ref_trace['delta'].float()).float().mean()),
        symbol_change=float(sym_changed / sym_total),
    )
    return row, trace, data, rgb


def _attach_action_value_fields(cand_row, base0_row, native_row, args):
    """计算每个候选相对 k=0 (Uniform_3B) 与 Native 的完整 RD 价值、失真/码率拆项与纯码率驱动标记。"""
    def _diff(ref_r):
        d_rd = float(cand_row['rd_stream_total'] - ref_r['rd_stream_total'])
        d_lp = float(cand_row['lpips'] - ref_r['lpips'])
        d_di = float(cand_row['dists'] - ref_r['dists'])
        d_dist = float(args.lpips_weight * d_lp + args.dists_weight * d_di)
        d_rate = float(d_rd - d_dist)
        return {
            'v_rd_total': float(-d_rd),
            'v_dist': float(-d_dist),
            'v_rate_rd': float(-d_rate),
            'd_lpips': d_lp,
            'd_dists': d_di,
            'd_bytes': int(cand_row['actual_bytes'] - ref_r['actual_bytes']),
            'rate_driven_gain': bool((d_rd < 0.0) and (d_dist > 0.0)),
        }

    v_vs_u0 = _diff(base0_row)
    v_vs_nat = _diff(native_row)
    out = dict(cand_row)
    out['value_vs_uniform_3b'] = v_vs_u0
    out['value_vs_native'] = v_vs_nat
    out['v_rd_vs_uniform_3b'] = v_vs_u0['v_rd_total']
    out['v_rd_vs_native'] = v_vs_nat['v_rd_total']
    out['rate_driven_vs_native'] = v_vs_nat['rate_driven_gain']
    return out


# ------------------------- 4. 统计、恢复率与 Top-M Regret 评估 -------------------------

def compute_topm_pruning_curves(bank_eval_rows, bank_key, phase1_mean_values, best3_native_rd, best3_teacher_rd, seed=36700):
    """按三种排序（真实 RD 上限 / 固定随机 200 次均值 / Phase 1 固定均值价值排序）计算 Top-M RD 与 Regret(M)。"""
    n_imgs = len(bank_eval_rows)
    if n_imgs == 0:
        return {}
    rd_mat = [[float(r['banks'][bank_key]['candidates'][k]['rd_stream_total']) for k in range(BANK_SIZE)] for r in bank_eval_rows]
    opt_rds = [min(row_rds) for row_rds in rd_mat]
    opt_mean = float(statistics.mean(opt_rds))
    teacher_gain = float(best3_native_rd - best3_teacher_rd)

    def _rec(rd_val):
        return float((best3_native_rd - rd_val) / teacher_gain) if teacher_gain > 1e-12 else 0.0

    def _eval_fixed_order(order):
        res = {}
        for m in TOPM_GRID:
            top_idx = order[:m]
            chosen_rds = [min(row_rds[k] for k in top_idx) for row_rds in rd_mat]
            regrets = [c - o for c, o in zip(chosen_rds, opt_rds, strict=True)]
            mean_rd = float(statistics.mean(chosen_rds))
            res[f'M{m}'] = {
                'M': int(m),
                'selected_slots': [int(k) for k in top_idx],
                'mean_rd_stream_total': mean_rd,
                'mean_regret_vs_full16': float(statistics.mean(regrets)),
                'max_regret_vs_full16': float(max(regrets)),
                'rd_recovery_vs_best3': _rec(mean_rd),
                'candidate_eval_reduction_ratio': float(BANK_SIZE / m),
            }
        return res

    # 1) 理想 Oracle 排序（每图按真实 RD 排序；仅作为上界参考，M>=1 时 Regret 恒为 0）
    oracle_curve = {
        f'M{m}': {
            'M': int(m),
            'mean_rd_stream_total': opt_mean,
            'mean_regret_vs_full16': 0.0,
            'rd_recovery_vs_best3': _rec(opt_mean),
            'candidate_eval_reduction_ratio': float(BANK_SIZE / m),
        }
        for m in TOPM_GRID
    }

    # 2) 固定随机排序基线（200 次独立固定种子随机排列平均）
    n_perm = 200
    rng = torch.Generator().manual_seed(int(seed) + ord(bank_key))
    rand_curve = {}
    for m in TOPM_GRID:
        rd_samples = []
        reg_samples = []
        for _ in range(n_perm):
            perm = torch.randperm(BANK_SIZE, generator=rng).tolist()[:m]
            c_rds = [min(row_rds[k] for k in perm) for row_rds in rd_mat]
            rd_samples.append(float(statistics.mean(c_rds)))
            reg_samples.append(float(statistics.mean(c - o for c, o in zip(c_rds, opt_rds, strict=True))))
        mean_rd = float(statistics.mean(rd_samples))
        rand_curve[f'M{m}'] = {
            'M': int(m),
            'n_permutations': n_perm,
            'mean_rd_stream_total': mean_rd,
            'std_rd_stream_total': float(statistics.pstdev(rd_samples)),
            'mean_regret_vs_full16': float(statistics.mean(reg_samples)),
            'std_regret_vs_full16': float(statistics.pstdev(reg_samples)),
            'rd_recovery_vs_best3': _rec(mean_rd),
            'candidate_eval_reduction_ratio': float(BANK_SIZE / m),
        }

    # 3) Phase 1 固定均值价值排序基线（零目标图适应，严格仅使用 Phase 1 的 8 图平均 V_k）
    p1_curve = None
    p1_order = None
    if phase1_mean_values is not None and len(phase1_mean_values) == BANK_SIZE:
        p1_order = sorted(range(BANK_SIZE), key=lambda k: (-float(phase1_mean_values[k]), k))
        p1_curve = _eval_fixed_order(p1_order)

    return {
        'oracle_true_rd_upper_bound': oracle_curve,
        'random_order_200_baseline': rand_curve,
        'phase1_mean_value_order_baseline': {
            'ranking_order': p1_order,
            'phase1_mean_v_rd_vs_uniform_3b': phase1_mean_values,
            'curve': p1_curve,
        } if p1_curve is not None else None,
    }


def _excl_max_gain_paired(rows, left, right):
    """剔除单张相对 right 改善最大的图像后，重新计算均值差与 95% CI（排除单图主导假象）。"""
    if len(rows) <= 2:
        return None
    diffs = [(r['image'], float(r[left]['rd_stream_total'] - r[right]['rd_stream_total'])) for r in rows]
    max_gain_img = min(diffs, key=lambda x: x[1])[0]
    sub = [r for r in rows if r['image'] != max_gain_img]
    res = s34.paired_with_rd_total(sub, left, right, None)
    res['excluded_max_gain_image'] = max_gain_img
    return res


def _load_phase2_teacher_ceilings(phase2_36a_dir, expected_chosen):
    """严格读取并逐图校验 Stage 36A Phase 2 同图同裁块（name, x, y, crop_seed, idx）的 B_T4 与 Best-of-3 上限。"""
    p_dir = Path(phase2_36a_dir)
    raw_p = p_dir / 'trajectories_raw.json'
    sum_p = p_dir / 'summary.json'
    if not (raw_p.is_file() and sum_p.is_file()):
        raise FileNotFoundError(f'缺少 Stage 36A Phase 2 历史文件: {p_dir}')
    p2_sum = json.loads(sum_p.read_text())
    if p2_sum.get('protocol', {}).get('phase') != 'phase2':
        raise RuntimeError(f'--phase2-36a-dir 不是 phase2 目录: {p2_sum.get("protocol", {}).get("phase")}')

    raw = json.loads(raw_p.read_text())
    rows_36a = raw['rows']
    tlogs_36a = raw['traj_logs']
    if len(rows_36a) != len(tlogs_36a):
        raise RuntimeError(f'Stage 36A Phase 2 rows/traj_logs 长度不一致 ({len(rows_36a)} vs {len(tlogs_36a)})')
    if len(rows_36a) < len(expected_chosen):
        raise RuntimeError(f'Stage 36A Phase 2 仅有 {len(rows_36a)} 图，少于期望 {len(expected_chosen)} 图')

    by_key = {}
    for r, tl in zip(rows_36a, tlogs_36a, strict=True):
        cm = tl['crop_meta']
        key = (r['image'], int(cm['x']), int(cm['y']), int(cm['crop_seed']), int(cm['idx']))
        if tl['image'] != r['image']:
            raise RuntimeError(f'36A Phase 2 rows 与 traj_logs 图像名错位: {r["image"]} vs {tl["image"]}')
        by_key[key] = {'row': r, 'crop_meta': cm}

    matched = []
    per_image_rows = {}
    for c in expected_chosen:
        cm = c['meta']
        exp_key = (c['name'], int(cm['x']), int(cm['y']), int(cm['crop_seed']), int(cm['idx']))
        if exp_key not in by_key:
            raise RuntimeError(f'Stage 36A Phase 2 缺少完全匹配的裁块 {exp_key}，拒绝跨裁块计算教师恢复率！')
        rec = by_key[exp_key]['row']
        matched.append(rec)
        per_image_rows[c['name']] = rec

    max_r = max(int(k.split('_T')[1]) for k in matched[0] if k.startswith('A_T'))
    tmax = f'T{max_r}'
    best3_rows = []
    win_counts = {'A': 0, 'B': 0, 'C': 0}
    for r in matched:
        w_arm = min(('A', 'B', 'C'), key=lambda a: float(r[f'{a}_{tmax}']['rd_stream_total']))
        win_counts[w_arm] += 1
        best3_rows.append(r[f'{w_arm}_{tmax}'])

    return {
        'n_images': len(matched),
        'max_rounds': max_r,
        'phase2_source_hashes': {
            'summary.json': base.sha256(sum_p),
            'trajectories_raw.json': base.sha256(raw_p),
        },
        'native': s33.average_metric_rows([r['native'] for r in matched]),
        'A_T0': s33.average_metric_rows([r['A_T0'] for r in matched]),
        'B_T0': s33.average_metric_rows([r['B_T0'] for r in matched]),
        'C_T0': s33.average_metric_rows([r['C_T0'] for r in matched]),
        'A_Tmax': s33.average_metric_rows([r[f'A_{tmax}'] for r in matched]),
        'B_Tmax': s33.average_metric_rows([r[f'B_{tmax}'] for r in matched]),
        'C_Tmax': s33.average_metric_rows([r[f'C_{tmax}'] for r in matched]),
        'Best3_Tmax': s33.average_metric_rows(best3_rows),
        'Best3_arm_wins': win_counts,
        'per_image_rows': per_image_rows,
    }


def compute_recovery_table(means, ceilings):
    """严格分指标（完整 RD / LPIPS / DISTS）计算相对 Native 的同图教师收益恢复率。"""
    if ceilings is None:
        return None
    nat = means['native']
    b_t = ceilings['B_Tmax']
    b3 = ceilings['Best3_Tmax']

    def _rec(m_val, n_val, t_val):
        denom = float(n_val - t_val)
        return float((n_val - m_val) / denom) if abs(denom) > 1e-12 else 0.0

    def _rel_gain(m_val, n_val):
        return float(1.0 - m_val / n_val) if abs(n_val) > 1e-12 else 0.0

    table = {}
    for lbl, m in means.items():
        if lbl == 'native':
            continue
        rd_rec_b3 = _rec(m['rd_stream_total'], nat['rd_stream_total'], b3['rd_stream_total'])
        rd_rec_bt = _rec(m['rd_stream_total'], nat['rd_stream_total'], b_t['rd_stream_total'])
        table[lbl] = {
            'rel_rd_gain_vs_native': _rel_gain(m['rd_stream_total'], nat['rd_stream_total']),
            'rel_lpips_gain_vs_native': _rel_gain(m['lpips'], nat['lpips']),
            'rel_dists_gain_vs_native': _rel_gain(m['dists'], nat['dists']),
            'rd_recovery_vs_best3': rd_rec_b3,
            'lpips_recovery_vs_best3': _rec(m['lpips'], nat['lpips'], b3['lpips']),
            'dists_recovery_vs_best3': _rec(m['dists'], nat['dists'], b3['dists']),
            'rd_recovery_vs_B_T4': rd_rec_bt,
            'lpips_recovery_vs_B_T4': _rec(m['lpips'], nat['lpips'], b_t['lpips']),
            'dists_recovery_vs_B_T4': _rec(m['dists'], nat['dists'], b_t['dists']),
            'gate_status_rd_vs_best3': (
                'pass_ge_50pct' if rd_rec_b3 >= 0.50 else ('borderline_40_to_50pct' if rd_rec_b3 >= 0.40 else 'below_40pct')
            ),
        }
    return table


# ------------------------- 5. 单划分评估主循环（支持分步 36B-1 -> 36B-2 断点复用） -------------------------

def _select_samples(args, prepared, train_items, split_name, n_images):
    splits = prepared[0]
    if split_name == 'phase1':
        samples = [{'item': it, 'name': it['name'], 'meta': it['meta'], 'is_cached_s34': True} for it in train_items[:n_images]]
        split_info = {
            'split': 'phase1',
            'role': 'bank_fit_and_phase1_value_order_reference',
            'n_selected': len(samples),
            'images': [s['name'] for s in samples],
        }
        return samples, split_info
    chosen, split_info = s36a.select_phase2_confirmation_crops(
        splits, train_items, n_images, args.seed, args.stage31_plan,
    )
    split_info['split'] = 'phase2'
    split_info['role'] = 'dev_validation_NOT_final_test_set'
    samples = [{'item': None, 'record': c['record'], 'name': c['name'], 'meta': c['meta'], 'is_cached_s34': False} for c in chosen]
    return samples, split_info


def _assert_matches_36a_row(live_row, ref_row, label, *, check_scale=True):
    if int(live_row['actual_bytes']) != int(ref_row['actual_bytes']):
        raise RuntimeError(f'{label}: actual_bytes 不一致 ({live_row["actual_bytes"]} vs {ref_row["actual_bytes"]})')
    if check_scale and int(live_row['scale_q8']) != int(ref_row['scale_q8']):
        raise RuntimeError(f'{label}: scale_q8 不一致 ({live_row["scale_q8"]} vs {ref_row["scale_q8"]})')
    for k in ('lpips', 'dists', 'rd_stream_total'):
        if abs(float(live_row[k]) - float(ref_row[k])) > 1e-6:
            raise RuntimeError(f'{label}: {k} 不一致 ({live_row[k]:.7f} vs {ref_row[k]:.7f})')


def evaluate_split(args, prepared, train_items, *, split_name, n_images, banks_to_run,
                   manifest_path, manifest, split_out_dir, phase1_value_orders=None, phase2_ceilings=None):
    """在指定划分（phase1 或 phase2）上评估单候选 2B、Base3_3B 及所选候选库（支持分步 --resume 复用）。"""
    _, model, device, metrics, lut, _ = prepared
    split_out_dir = Path(split_out_dir)
    split_out_dir.mkdir(parents=True, exist_ok=True)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = split_out_dir
    scale_min = float(getattr(model.codec_model.gaussian_encoder, 'scale_min', 0.11))

    base_net = s35.load_base(args, prepared)
    m2_head = s35.reload_deployment(args.ckpt_m2, device).requires_grad_(False).eval()
    banks = {
        b: StructuredActionBank.load(
            b, manifest_path, device=device, scale_min=scale_min,
            base_net=base_net, m2_head=m2_head,
        )
        for b in banks_to_run
    }
    # 任选一个已加载库即可提供共享锚点 k=0,1,2（三库完全相同）
    anchor_bank = banks[banks_to_run[0]]

    samples, split_info = _select_samples(args, prepared, train_items, split_name, n_images)
    seen = set()
    summary_rows = []
    bank_eval_rows = []
    checks = {
        'all_images_anchor_2b_matches_stage36a': (split_name == 'phase2'),
        'phase1_live_feat10_matches_saved_pt_img0': False,
        'img0_all_candidates_independent_verified': {b: False for b in banks_to_run},
        'all_images_selected_independent_verified': {b: True for b in banks_to_run},
        'base3_all_images_independent_verified': True,
    }

    for img_idx, samp in enumerate(samples):
        name = samp['name']
        meta = samp['meta']
        expected_crop_meta = {k: meta[k] for k in ('name', 'x', 'y', 'crop_seed', 'idx')}
        img_dir = split_out_dir / f'img_{img_idx:02d}_{Path(name).stem}'
        img_dir.mkdir(parents=True, exist_ok=True)
        anchor_rec_path = img_dir / 'anchors_and_baselines.json'
        anchor_pt_path = img_dir / 'anchors_and_baselines.pt'

        # 判断哪些部分需要计算（若全部缓存有效则免建 exp，直接跳过 GPU 计算）
        anchors_cached = None
        if args.resume and anchor_rec_path.is_file() and anchor_pt_path.is_file():
            try:
                ar = json.loads(anchor_rec_path.read_text())
                apt = torch.load(anchor_pt_path, map_location='cpu', weights_only=True)
                if (ar.get('image') == name
                        and ar.get('crop_meta') == expected_crop_meta
                        and ar.get('protocol_version') == PROTOCOL_VERSION
                        and ar.get('ckpt_m2_sha256') == manifest['ckpt_m2_sha256']
                        and 'causal_features' in apt
                        and 'feat10' in apt['causal_features']
                        and apt.get('image') == name):
                    anchors_cached = ar
            except Exception:
                anchors_cached = None

        banks_cached = {}
        for b in banks_to_run:
            br_p = img_dir / f'bank_{b}_record.json'
            bt_p = img_dir / f'bank_{b}_tensors.pt'
            if args.resume and br_p.is_file() and bt_p.is_file():
                try:
                    br = json.loads(br_p.read_text())
                    bpt = torch.load(bt_p, map_location='cpu', weights_only=True)
                    if (br.get('image') == name
                            and br.get('crop_meta') == expected_crop_meta
                            and br.get('bank_sha256') == manifest['banks'][b]['sha256']
                            and 'actual_uniqueness' in br
                            and bpt.get('image') == name):
                        banks_cached[b] = br
                except Exception:
                    pass

        need_gpu = (anchors_cached is None) or (len(banks_cached) < len(banks_to_run))
        exp = None
        h_f = z_f = mu0 = sigma0 = prob6 = feat10 = None
        prior_extract_wall_sec = 0.0
        uniform_cache = {}
        if need_gpu:
            t_pri0 = _sync_time(device)
            if samp['is_cached_s34']:
                exp = s35.crop_experiment(sub_args, prepared, samp['item'], img_dir, seen)
            else:
                torch.manual_seed(meta['crop_seed'])
                ref = fit.train_tensor((samp['record'], meta['x'], meta['y']), 512, device, seen)
                source = free.source_for(model, ref, meta['crop_seed'])
                exp = s33.CropExperiment(sub_args, model, metrics, lut, ref, source, img_dir, name)
            pri = s32b.extract_stage33_priors(model, lut, exp.padded_ref, exp.source, verify_causal=True)
            h_f, z_f, mu0, sigma0 = pri['h'], pri['z'], pri['mu0'], pri['sigma0']
            prob6 = s35.extract_prob_summary_6ch(mu0, sigma0, grid_hw=z_f.shape[-2:], scale_min=scale_min)
            feat10 = extract_shared_prior_features_10ch(h_f, z_f, prob6)
            prior_extract_wall_sec = float(_sync_time(device) - t_pri0)

            # Phase 1 首图校验：活体解码端 10 通道特征与离线保存的 Phase 1 .pt 特征精确一致
            if split_name == 'phase1' and img_idx == 0:
                p1_pt_path = Path(args.phase1_dir) / 'trajectories_tensors' / f'img_00_{Path(name).stem}.pt'
                p1_pt = torch.load(p1_pt_path, map_location='cpu', weights_only=True)
                cp_saved = p1_pt['causal_priors']
                f_saved = extract_shared_prior_features_10ch(cp_saved['h'], cp_saved['z'], cp_saved['prob6'])
                torch.testing.assert_close(feat10.cpu(), f_saved, atol=1e-5, rtol=1e-5)
                checks['phase1_live_feat10_matches_saved_pt_img0'] = True

        # --- Step A: 单候选 2B 基线 + 共享 3 个真实 3B 锚点（k=0,1,2）与 Base3_3B ---
        if anchors_cached is None:
            r_u2, _ = s33.measure_compact_with_trace(args, exp, 'Uniform_2B', 'uniform', None, 2)
            r_b2, _ = s33.measure_compact_with_trace(args, exp, 'Antithetic_2B', 'hz', base_net, 2)
            r_c2, _ = s35.measure_causal_compact(args, exp, 'M2_s2_2B', m2_head, 2)
            for lbl_tmp in ('Uniform_2B', 'Antithetic_2B', 'M2_s2_2B'):
                p_tmp = exp.out / f'{lbl_tmp}.bin'
                if p_tmp.is_file():
                    p_tmp.unlink()

            anchor_2b_ok = False
            if split_name == 'phase2':
                if phase2_ceilings is None or name not in phase2_ceilings['per_image_rows']:
                    raise RuntimeError(f'Phase 2 缺少同图 Stage 36A 历史校验记录: {name}')
                ref_36a = phase2_ceilings['per_image_rows'][name]
                _assert_matches_36a_row(exp.native_row, ref_36a['native'], f'36B:{name}:Native_vs_36A', check_scale=False)
                _assert_matches_36a_row(r_u2, ref_36a['A_T0'], f'36B:{name}:Uniform_2B_vs_36A_A_T0')
                _assert_matches_36a_row(r_b2, ref_36a['B_T0'], f'36B:{name}:Antithetic_2B_vs_36A_B_T0')
                _assert_matches_36a_row(r_c2, ref_36a['C_T0'], f'36B:{name}:M2_s2_2B_vs_36A_C_T0')
                anchor_2b_ok = True

            anchor_cands = []
            anchor_grids = []
            anchor_bins = {}
            anchor_traces = {}
            anchor_rgbs = {}
            for k in (0, 1, 2):
                grid8, pre_hit, is_deg = anchor_bank.compute_grid8_with_audit(k, h_f, z_f, mu0=mu0, sigma0=sigma0, prob6=prob6)
                row_k, tr_k, data_k, rgb_k = measure_bank_compact_3b(
                    args, exp, anchor_bank, k, f'anchor_k{k}',
                    uniform_cache=uniform_cache,
                    run_independent_verify=(img_idx == 0),
                    manifest_path=manifest_path,
                )
                row_k['spatial_stats'] = grid_spatial_stats(grid8, pre_clamp_hit_frac_8=pre_hit, is_degenerate=is_deg)
                row_k['rgb_sha256'] = tensor_sha256(rgb_k)
                row_k['rgb_uint8_sha256'] = tensor_sha256(_rgb_to_uint8_strict(rgb_k))
                row_k['trace_sha256'] = trace_sha256(tr_k)
                anchor_cands.append(row_k)
                anchor_grids.append(grid8.detach().float().cpu())
                anchor_bins[k] = data_k
                anchor_traces[k] = tr_k
                anchor_rgbs[k] = rgb_k

            # 计算 3 个锚点的价值字段（相对 Uniform_3B 与 Native）
            u0_row = anchor_cands[0]
            anchor_cands = [_attach_action_value_fields(c, u0_row, exp.native_row, args) for c in anchor_cands]

            # 确定 Base3_3B 最佳槽位并保存真实 .bin + 完成独立解码器验证
            best_b3_k = min((0, 1, 2), key=lambda k: float(anchor_cands[k]['rd_stream_total']))
            b3_bin_path = img_dir / f'Base3_selected_k{best_b3_k}.bin'
            b3_bin_path.write_bytes(anchor_bins[best_b3_k])
            ind_b3 = independent_decode_3b(
                b3_bin_path, anchor_bank.bank_type, manifest_path,
                model=exp.model, codec=exp.codec, lut=exp.lut, device=device,
            )
            rate.verify_trace(anchor_traces[best_b3_k], ind_b3['trace'])
            if not torch.equal(anchor_rgbs[best_b3_k], ind_b3['rgb']):
                raise RuntimeError(f'Base3 独立解码原始张量不一致: {name}')
            if not torch.equal(_rgb_to_uint8_strict(anchor_rgbs[best_b3_k]), _rgb_to_uint8_strict(ind_b3['rgb'])):
                raise RuntimeError(f'Base3 独立解码 uint8 RGB8 不一致: {name}')

            b3_enc = float(sum(c['encode_wall_sec'] for c in anchor_cands))
            b3_dec = float(sum(c['decode_wall_sec'] for c in anchor_cands))
            b3_met = float(sum(c['metric_wall_sec'] for c in anchor_cands))
            b3_search = float(sum(c['cand_search_wall_sec'] for c in anchor_cands))
            b3_verify = float(sum(c['verification_wall_sec'] for c in anchor_cands) + ind_b3['independent_decode_sec'])
            base3_row = dict(anchor_cands[best_b3_k])
            base3_row['selected_cand_idx'] = int(best_b3_k)
            base3_row['independent_verified'] = True
            base3_row['prior_extract_wall_sec'] = prior_extract_wall_sec
            base3_row['bank_encode_wall_sec'] = b3_enc
            base3_row['bank_decode_wall_sec'] = b3_dec
            base3_row['bank_metric_wall_sec'] = b3_met
            base3_row['bank_search_wall_sec'] = b3_search
            base3_row['end_to_end_wall_sec'] = float(prior_extract_wall_sec + b3_search)
            base3_row['verification_wall_sec'] = b3_verify
            base3_row['bank_total_trials'] = int(sum(c['trials'] for c in anchor_cands))

            anchors_cached = {
                'image': name,
                'crop_meta': expected_crop_meta,
                'protocol_version': PROTOCOL_VERSION,
                'ckpt_m2_sha256': manifest['ckpt_m2_sha256'],
                'prior_extract_wall_sec': prior_extract_wall_sec,
                'native': exp.native_row,
                'Uniform_2B': r_u2,
                'Antithetic_2B': r_b2,
                'M2_s2_2B': r_c2,
                'anchors_3b': anchor_cands,
                'Base3_3B': base3_row,
                'anchor_2b_verified_vs_stage36a': bool(anchor_2b_ok),
                'img0_phase1_feat10_verified': bool(checks['phase1_live_feat10_matches_saved_pt_img0'] if (split_name == 'phase1' and img_idx == 0) else False),
            }
            s34.atomic_torch_save({
                'image': name,
                'crop_meta': expected_crop_meta,
                'causal_features': {
                    'h': h_f.detach().float().cpu(),
                    'z': z_f.detach().float().cpu(),
                    'prob6': prob6.detach().float().cpu(),
                    'feat10': feat10.detach().float().cpu(),
                },
                'anchor_grids_3': torch.stack(anchor_grids, dim=0),
                'anchor_bins_3_u8': {
                    str(k): torch.tensor(list(anchor_bins[k]), dtype=torch.uint8)
                    for k in (0, 1, 2)
                },
            }, anchor_pt_path)
            s31.save_atomic(anchor_rec_path, anchors_cached)
        else:
            if split_name == 'phase2' and not anchors_cached.get('anchor_2b_verified_vs_stage36a', False):
                checks['all_images_anchor_2b_matches_stage36a'] = False
            if img_idx == 0 and split_name == 'phase1':
                checks['phase1_live_feat10_matches_saved_pt_img0'] = bool(anchors_cached.get('img0_phase1_feat10_verified', False))
            if not anchors_cached['Base3_3B'].get('independent_verified', False):
                checks['base3_all_images_independent_verified'] = False

        # --- Step B: 逐库评估 k=3..15，与 k=0..2 合并形成完整 K=16 候选集并做独立解码验证 ---
        anchor_cands_3 = anchors_cached['anchors_3b']
        u0_row = anchor_cands_3[0]
        native_row = anchors_cached['native']
        cached_prior_sec = float(anchors_cached.get('prior_extract_wall_sec', prior_extract_wall_sec))
        anchor_pt_loaded = None

        img_banks_out = {}
        for b in banks_to_run:
            if b in banks_cached:
                br = banks_cached[b]
                img_banks_out[b] = br
                if img_idx == 0:
                    checks['img0_all_candidates_independent_verified'][b] = bool(br.get('img0_all_16_independent_verified', False))
                if not br['selected_row'].get('independent_verified', False):
                    checks['all_images_selected_independent_verified'][b] = False
                continue

            bank = banks[b]
            if anchor_pt_loaded is None:
                anchor_pt_loaded = torch.load(anchor_pt_path, map_location='cpu', weights_only=True)

            # 首图额外对复用锚点 k=0..2 在当前 bank 文件下做独立重载解码验证（比特级 rgb + uint8 + trace SHA-256，确保 16/16 全覆盖）
            img0_anchors_ok = True
            extra_verify_sec = 0.0
            if img_idx == 0:
                for k in (0, 1, 2):
                    tmp_b = img_dir / f'_verify_img0_{b}_k{k}.bin'
                    tmp_b.write_bytes(bytes(anchor_pt_loaded['anchor_bins_3_u8'][str(k)].tolist()))
                    ind_a = independent_decode_3b(
                        tmp_b, b, manifest_path,
                        model=exp.model, codec=exp.codec, lut=exp.lut, device=device,
                    )
                    tmp_b.unlink()
                    extra_verify_sec += float(ind_a['independent_decode_sec'])
                    if (ind_a['bin_bytes'] != anchor_cands_3[k]['actual_bytes']
                            or ind_a['scale_q8'] != anchor_cands_3[k]['scale_q8']
                            or ind_a['cand_idx'] != k
                            or tensor_sha256(ind_a['rgb']) != anchor_cands_3[k]['rgb_sha256']
                            or tensor_sha256(_rgb_to_uint8_strict(ind_a['rgb'])) != anchor_cands_3[k]['rgb_uint8_sha256']
                            or trace_sha256(ind_a['trace']) != anchor_cands_3[k]['trace_sha256']):
                        img0_anchors_ok = False
                        raise RuntimeError(f'首图独立重载锚点比特级校验失败: bank={b}, k={k}')

            nonanchor_cands = []
            nonanchor_grids = []
            nonanchor_bins = {}
            nonanchor_traces = {}
            nonanchor_rgbs = {}
            for k in range(3, BANK_SIZE):
                grid8, pre_hit, is_deg = bank.compute_grid8_with_audit(k, h_f, z_f, mu0=mu0, sigma0=sigma0, prob6=prob6)
                row_k, tr_k, data_k, rgb_k = measure_bank_compact_3b(
                    args, exp, bank, k, f'bank_{b}_k{k:02d}',
                    uniform_cache=uniform_cache,
                    run_independent_verify=(img_idx == 0),
                    manifest_path=manifest_path,
                )
                row_k['spatial_stats'] = grid_spatial_stats(grid8, pre_clamp_hit_frac_8=pre_hit, is_degenerate=is_deg)
                row_k = _attach_action_value_fields(row_k, u0_row, native_row, args)
                nonanchor_cands.append(row_k)
                nonanchor_grids.append(grid8.detach().float().cpu())
                nonanchor_bins[k] = data_k
                nonanchor_traces[k] = tr_k
                nonanchor_rgbs[k] = rgb_k

            all_cands_16 = [dict(c) for c in anchor_cands_3] + nonanchor_cands
            # 写入每图真实排序（0=最优）
            order_true = sorted(range(BANK_SIZE), key=lambda idx_k: float(all_cands_16[idx_k]['rd_stream_total']))
            for rank_pos, idx_k in enumerate(order_true):
                all_cands_16[idx_k]['true_rd_rank'] = int(rank_pos)

            best_k = int(order_true[0])
            sel_bin_path = img_dir / f'Bank_{b}_selected_k{best_k:02d}.bin'
            if best_k < 3:
                sel_bin_path.write_bytes(bytes(anchor_pt_loaded['anchor_bins_3_u8'][str(best_k)].tolist()))
                ind_sel = independent_decode_3b(
                    sel_bin_path, b, manifest_path,
                    model=exp.model, codec=exp.codec, lut=exp.lut, device=device,
                )
                extra_verify_sec += float(ind_sel['independent_decode_sec'])
                if (ind_sel['bin_bytes'] != all_cands_16[best_k]['actual_bytes']
                        or ind_sel['scale_q8'] != all_cands_16[best_k]['scale_q8']
                        or ind_sel['cand_idx'] != best_k
                        or tensor_sha256(ind_sel['rgb']) != all_cands_16[best_k]['rgb_sha256']
                        or tensor_sha256(_rgb_to_uint8_strict(ind_sel['rgb'])) != all_cands_16[best_k]['rgb_uint8_sha256']
                        or trace_sha256(ind_sel['trace']) != all_cands_16[best_k]['trace_sha256']):
                    raise RuntimeError(f'选中锚点独立解码比特级校验失败: {name} bank={b} k={best_k}')
            else:
                sel_bin_path.write_bytes(nonanchor_bins[best_k])
                ind_sel = independent_decode_3b(
                    sel_bin_path, b, manifest_path,
                    model=exp.model, codec=exp.codec, lut=exp.lut, device=device,
                )
                extra_verify_sec += float(ind_sel['independent_decode_sec'])
                rate.verify_trace(nonanchor_traces[best_k], ind_sel['trace'])
                if not torch.equal(nonanchor_rgbs[best_k], ind_sel['rgb']):
                    raise RuntimeError(f'选中候选独立解码原始张量不一致: {name} bank={b} k={best_k}')
                if not torch.equal(_rgb_to_uint8_strict(nonanchor_rgbs[best_k]), _rgb_to_uint8_strict(ind_sel['rgb'])):
                    raise RuntimeError(f'选中候选独立解码 uint8 RGB8 不一致: {name} bank={b} k={best_k}')

            b_enc = float(sum(c['encode_wall_sec'] for c in all_cands_16))
            b_dec = float(sum(c['decode_wall_sec'] for c in all_cands_16))
            b_met = float(sum(c['metric_wall_sec'] for c in all_cands_16))
            b_search = float(sum(c['cand_search_wall_sec'] for c in all_cands_16))
            b_verify = float(sum(c['verification_wall_sec'] for c in all_cands_16) + extra_verify_sec)

            selected_row = dict(all_cands_16[best_k])
            selected_row['selected_cand_idx'] = best_k
            selected_row['selected_slot_name'] = bank.slot_names[best_k]
            selected_row['independent_verified'] = True
            selected_row['prior_extract_wall_sec'] = cached_prior_sec
            selected_row['bank_encode_wall_sec'] = b_enc
            selected_row['bank_decode_wall_sec'] = b_dec
            selected_row['bank_metric_wall_sec'] = b_met
            selected_row['bank_search_wall_sec'] = b_search
            selected_row['end_to_end_wall_sec'] = float(cached_prior_sec + b_search)
            selected_row['verification_wall_sec'] = b_verify
            selected_row['bank_total_trials'] = int(sum(c['trials'] for c in all_cands_16))

            # 子库免费拆解：R_zero_only（排除 k=1,2 的纯零先验随机 14 候选）与 S_zero_fit（排除 S-C Ridge 的 13 候选）
            sub_selections = {}
            if b == 'R':
                rz_idx = min([0, *range(3, BANK_SIZE)], key=lambda idx_k: float(all_cands_16[idx_k]['rd_stream_total']))
                sub_selections['R_zero_only_3B'] = {**all_cands_16[rz_idx], 'selected_cand_idx': int(rz_idx)}
            if b == 'S':
                sz_idx = min(range(0, 13), key=lambda idx_k: float(all_cands_16[idx_k]['rd_stream_total']))
                sub_selections['S_zero_fit_3B'] = {**all_cands_16[sz_idx], 'selected_cand_idx': int(sz_idx)}

            img0_all16_ok = bool(img0_anchors_ok and all(c['independent_verified'] for c in nonanchor_cands)) if img_idx == 0 else False
            if img_idx == 0:
                checks['img0_all_candidates_independent_verified'][b] = img0_all16_ok

            all_grids_16 = torch.cat((anchor_pt_loaded['anchor_grids_3'], torch.stack(nonanchor_grids, dim=0)), dim=0)
            actual_uniqueness = count_effective_unique_grids(all_grids_16)

            br = {
                'image': name,
                'crop_meta': expected_crop_meta,
                'bank_type': b,
                'bank_sha256': manifest['banks'][b]['sha256'],
                'selected_cand_idx': best_k,
                'selected_row': selected_row,
                'sub_selections': sub_selections,
                'actual_uniqueness': actual_uniqueness,
                'candidates': all_cands_16,
                'img0_all_16_independent_verified': img0_all16_ok,
            }
            s34.atomic_torch_save({
                'image': name,
                'crop_meta': expected_crop_meta,
                'bank_type': b,
                'bank_sha256': manifest['banks'][b]['sha256'],
                'cand_grids_16': all_grids_16,
                'v_rd_vs_uniform_3b': torch.tensor([c['v_rd_vs_uniform_3b'] for c in all_cands_16], dtype=torch.float32),
                'v_rd_vs_native': torch.tensor([c['v_rd_vs_native'] for c in all_cands_16], dtype=torch.float32),
                'rd_stream_total': torch.tensor([c['rd_stream_total'] for c in all_cands_16], dtype=torch.float32),
                'selected_cand_idx': best_k,
            }, img_dir / f'bank_{b}_tensors.pt')
            s31.save_atomic(img_dir / f'bank_{b}_record.json', br)
            img_banks_out[b] = br

        row = {
            'image': name,
            'native': anchors_cached['native'],
            'Uniform_2B': anchors_cached['Uniform_2B'],
            'Antithetic_2B': anchors_cached['Antithetic_2B'],
            'M2_s2_2B': anchors_cached['M2_s2_2B'],
            'Base3_3B': anchors_cached['Base3_3B'],
        }
        for b in banks_to_run:
            row[f'Bank_{b}_3B'] = img_banks_out[b]['selected_row']
            for sub_lbl, sub_row in img_banks_out[b].get('sub_selections', {}).items():
                row[sub_lbl] = sub_row
        summary_rows.append(row)
        bank_eval_rows.append({
            'img_idx': img_idx,
            'image': name,
            'crop_meta': expected_crop_meta,
            'native': anchors_cached['native'],
            'Base3_3B': anchors_cached['Base3_3B'],
            'banks': img_banks_out,
        })

        parts = [
            f"nat={row['native']['rd_stream_total']:.5f}",
            f"B3={row['Base3_3B']['rd_stream_total']:.5f}(k{row['Base3_3B']['selected_cand_idx']},{row['Base3_3B']['bank_search_wall_sec']:.1f}s)",
        ]
        for b in banks_to_run:
            sr = row[f'Bank_{b}_3B']
            parts.append(f"{b}={sr['rd_stream_total']:.5f}(k{sr['selected_cand_idx']},{sr['bank_search_wall_sec']:.1f}s)")
        print(f'[36B-{split_name} {img_idx+1:2d}/{len(samples)}] {name} ' + ' | '.join(parts), flush=True)

        if exp is not None:
            del exp
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------- 6. 汇总均值、容差配对 CI、槽位审计、恢复率与 Top-M Regret -------------------------
    labels = ['native', 'Uniform_2B', 'Antithetic_2B', 'M2_s2_2B', 'Base3_3B']
    for b in banks_to_run:
        if f'Bank_{b}_3B' in summary_rows[0]:
            labels.append(f'Bank_{b}_3B')
    for extra_lbl in ('R_zero_only_3B', 'S_zero_fit_3B'):
        if extra_lbl in summary_rows[0]:
            labels.append(extra_lbl)

    means = {lbl: s33.average_metric_rows([r[lbl] for r in summary_rows]) for lbl in labels}
    byte_stats = {lbl: s33.byte_error_summary(summary_rows, lbl, args.byte_tolerance) for lbl in labels if lbl != 'native'}

    # Base3 诊断 + 各候选库槽位命中直方图、完整搜索耗时、有效候选数与平滑度/裁剪审计
    b3_rows = [r['Base3_3B'] for r in bank_eval_rows]
    b3_hist = {f'k{k:02d}_{SLOT_NAMES_BASE[k]}': 0 for k in (0, 1, 2)}
    for sr in b3_rows:
        k_sel = int(sr['selected_cand_idx'])
        b3_hist[f'k{k_sel:02d}_{SLOT_NAMES_BASE[k_sel]}'] += 1
    base3_diagnostics = {
        'selection_histogram': b3_hist,
        'rate_driven_selected_count': int(sum(1 for sr in b3_rows if sr.get('rate_driven_vs_native', False))),
        'mean_prior_extract_wall_sec': float(statistics.mean(sr['prior_extract_wall_sec'] for sr in b3_rows)),
        'mean_bank_encode_wall_sec': float(statistics.mean(sr['bank_encode_wall_sec'] for sr in b3_rows)),
        'mean_bank_decode_wall_sec': float(statistics.mean(sr['bank_decode_wall_sec'] for sr in b3_rows)),
        'mean_bank_metric_wall_sec': float(statistics.mean(sr['bank_metric_wall_sec'] for sr in b3_rows)),
        'mean_bank_search_wall_sec': float(statistics.mean(sr['bank_search_wall_sec'] for sr in b3_rows)),
        'mean_end_to_end_wall_sec': float(statistics.mean(sr['end_to_end_wall_sec'] for sr in b3_rows)),
        'mean_verification_wall_sec': float(statistics.mean(sr['verification_wall_sec'] for sr in b3_rows)),
        'mean_bank_total_trials': float(statistics.mean(sr['bank_total_trials'] for sr in b3_rows)),
        'mean_selected_decode_wall_sec': float(statistics.mean(sr['decode_wall_sec'] for sr in b3_rows)),
    }

    bank_diagnostics = {}
    phase1_mean_v_by_bank = {}
    for b in banks_to_run:
        slot_names = banks[b].slot_names
        sel_hist = {f'k{k:02d}_{slot_names[k]}': 0 for k in range(BANK_SIZE)}
        for r in bank_eval_rows:
            k_sel = int(r['banks'][b]['selected_cand_idx'])
            sel_hist[f'k{k_sel:02d}_{slot_names[k_sel]}'] += 1
        mean_v_per_slot = [
            float(statistics.mean(r['banks'][b]['candidates'][k]['v_rd_vs_uniform_3b'] for r in bank_eval_rows))
            for k in range(BANK_SIZE)
        ]
        phase1_mean_v_by_bank[b] = mean_v_per_slot
        sel_rows = [r['banks'][b]['selected_row'] for r in bank_eval_rows]
        uniq_counts = [int(r['banks'][b]['actual_uniqueness']['effective_unique_candidates']) for r in bank_eval_rows]
        deg_counts = [len(r['banks'][b]['actual_uniqueness']['degenerate_non_k0_slots']) for r in bank_eval_rows]
        slot_spatial_summary = []
        for k in range(BANK_SIZE):
            c_list = [r['banks'][b]['candidates'][k] for r in bank_eval_rows]
            slot_spatial_summary.append({
                'slot': k,
                'name': slot_names[k],
                'selected_count': sel_hist[f'k{k:02d}_{slot_names[k]}'],
                'mean_v_rd_vs_uniform_3b': mean_v_per_slot[k],
                'mean_v_rd_vs_native': float(statistics.mean(c['v_rd_vs_native'] for c in c_list)),
                'mean_std_32': float(statistics.mean(c['spatial_stats']['std_32'] for c in c_list)),
                'mean_tv_32': float(statistics.mean(c['spatial_stats']['tv_32'] for c in c_list)),
                'mean_pre_clamp_hit_frac_8': float(statistics.mean(c['spatial_stats'].get('pre_clamp_hit_frac_8', 0.0) for c in c_list)),
                'mean_post_clamp_boundary_frac_8': float(statistics.mean(c['spatial_stats'].get('post_clamp_boundary_frac_8', c['spatial_stats']['clamp_hit_frac_8']) for c in c_list)),
                'n_images_degenerate': int(sum(1 for c in c_list if c['spatial_stats'].get('is_degenerate', False))),
            })
        bank_diagnostics[b] = {
            'nominal_unique_candidates': int(manifest['banks'][b]['effective_unique_candidates']),
            'actual_unique_candidates_mean': float(statistics.mean(uniq_counts)),
            'actual_unique_candidates_min': int(min(uniq_counts)),
            'actual_unique_candidates_per_image': uniq_counts,
            'actual_degenerate_non_k0_slots_mean': float(statistics.mean(deg_counts)),
            'n_distinct_slots_selected': int(sum(1 for v in sel_hist.values() if v > 0)),
            'selection_histogram': sel_hist,
            'rate_driven_selected_count': int(sum(1 for sr in sel_rows if sr.get('rate_driven_vs_native', False))),
            'mean_prior_extract_wall_sec': float(statistics.mean(sr['prior_extract_wall_sec'] for sr in sel_rows)),
            'mean_bank_encode_wall_sec': float(statistics.mean(sr['bank_encode_wall_sec'] for sr in sel_rows)),
            'mean_bank_decode_wall_sec': float(statistics.mean(sr['bank_decode_wall_sec'] for sr in sel_rows)),
            'mean_bank_metric_wall_sec': float(statistics.mean(sr['bank_metric_wall_sec'] for sr in sel_rows)),
            'mean_bank_search_wall_sec': float(statistics.mean(sr['bank_search_wall_sec'] for sr in sel_rows)),
            'mean_end_to_end_wall_sec': float(statistics.mean(sr['end_to_end_wall_sec'] for sr in sel_rows)),
            'mean_verification_wall_sec': float(statistics.mean(sr['verification_wall_sec'] for sr in sel_rows)),
            'mean_bank_total_trials': float(statistics.mean(sr['bank_total_trials'] for sr in sel_rows)),
            'mean_selected_decode_wall_sec': float(statistics.mean(sr['decode_wall_sec'] for sr in sel_rows)),
            'per_slot_summary': slot_spatial_summary,
        }

    # 配对 95% Bootstrap CI（全样本 + 4B/8B 相对 Native 目标容差 + 剔除最大收益图敏感性）
    candidate_pairs = [
        ('Bank_S_3B', 'native'),
        ('Bank_S_3B', 'Base3_3B'),
        ('Bank_S_3B', 'Bank_R_3B'),
        ('Bank_S_3B', 'Bank_P_3B'),
        ('Bank_S_3B', 'M2_s2_2B'),
        ('Bank_S_3B', 'Antithetic_2B'),
        ('Bank_S_3B', 'S_zero_fit_3B'),
        ('S_zero_fit_3B', 'Base3_3B'),
        ('S_zero_fit_3B', 'Bank_R_3B'),
        ('Bank_P_3B', 'Bank_R_3B'),
        ('Bank_P_3B', 'Base3_3B'),
        ('Bank_P_3B', 'native'),
        ('Bank_R_3B', 'Base3_3B'),
        ('Bank_R_3B', 'native'),
        ('Bank_R_3B', 'M2_s2_2B'),
        ('R_zero_only_3B', 'native'),
        ('Base3_3B', 'native'),
        ('Base3_3B', 'M2_s2_2B'),
        ('Base3_3B', 'Antithetic_2B'),
    ]
    paired = {}
    excl_max_sensitivity = {}
    for l_k, r_k in candidate_pairs:
        if l_k not in means or r_k not in means:
            continue
        paired[f'{l_k}__{r_k}__all'] = s34.paired_with_rd_total(summary_rows, l_k, r_k, None)
        paired[f'{l_k}__{r_k}__native_tol8B'] = s36a.paired_with_native_target_tol(summary_rows, l_k, r_k, 8)
        paired[f'{l_k}__{r_k}__native_tol4B'] = s36a.paired_with_native_target_tol(summary_rows, l_k, r_k, 4)
        if l_k in ('Bank_S_3B', 'Bank_P_3B', 'Bank_R_3B', 'Base3_3B') and r_k in ('native', 'Base3_3B', 'Bank_R_3B'):
            excl_max_sensitivity[f'{l_k}__{r_k}'] = _excl_max_gain_paired(summary_rows, l_k, r_k)

    recovery_table = compute_recovery_table(means, phase2_ceilings) if split_name == 'phase2' else None
    topm_curves = None
    if split_name == 'phase2' and phase2_ceilings is not None:
        nat_rd = float(means['native']['rd_stream_total'])
        b3_rd = float(phase2_ceilings['Best3_Tmax']['rd_stream_total'])
        topm_curves = {
            b: compute_topm_pruning_curves(
                bank_eval_rows, b,
                phase1_value_orders.get(b) if phase1_value_orders else None,
                nat_rd, b3_rd, seed=args.seed + 36700,
            )
            for b in banks_to_run
        }

    split_hard_ok = bool(
        checks['base3_all_images_independent_verified']
        and all(checks['img0_all_candidates_independent_verified'].values())
        and all(checks['all_images_selected_independent_verified'].values())
        and (checks['phase1_live_feat10_matches_saved_pt_img0'] if split_name == 'phase1' else checks['all_images_anchor_2b_matches_stage36a'])
    )

    summary = {
        'protocol': {
            'protocol_version': PROTOCOL_VERSION,
            'split': split_name,
            'split_info': split_info,
            'n_images': len(samples),
            'bank_size': BANK_SIZE,
            'banks_evaluated': list(banks_to_run),
            'prelocked_primary_bank': PRELOCKED_PRIMARY_BANK,
            'prelocked_primary_comparisons': [
                'Bank_S_3B__native__all',
                'Bank_S_3B__Base3_3B__all',
                'Bank_S_3B__Bank_R_3B__all',
            ],
            'byte_overhead_protocol': '3B = 2B int16 scale_q8 + 1B uint8 cand_idx ∈ [0,15] (all 3B included in rate matching and RD; shared bank agreed a priori)',
            'bootstrap_resamples': 4000,
            'sigma_med_abs_u_star': manifest['sigma_med_abs_u_star'],
            'ridge_lambda_prelocked': manifest['ridge_lambda'],
            'checks': checks,
            'all_hard_checks_passed': split_hard_ok,
        },
        'phase2_teacher_ceilings_ref': (
            {k: v for k, v in phase2_ceilings.items() if k != 'per_image_rows'}
            if phase2_ceilings is not None else None
        ),
        'means': means,
        'byte_error_summary': byte_stats,
        'teacher_recovery_table': recovery_table,
        'base3_diagnostics': base3_diagnostics,
        'bank_diagnostics': bank_diagnostics,
        'topm_pruning_regret': topm_curves,
        'paired': paired,
        'excl_max_gain_sensitivity': excl_max_sensitivity,
    }
    s31.save_atomic(split_out_dir / 'bank_eval_raw.json', {'rows': summary_rows, 'bank_eval_rows': bank_eval_rows})
    s31.save_atomic(split_out_dir / 'summary.json', summary)
    return summary, phase1_mean_v_by_bank


# ------------------------- 7. CLI 与总入口 -------------------------

def parse_banks(raw):
    items = [x.strip().upper() for x in raw.split(',') if x.strip()]
    if not items or any(x not in ALL_BANKS for x in items):
        raise ValueError(f'--banks 仅支持 {ALL_BANKS} 的逗号分隔子集，收到: {raw}')
    seen = []
    for x in items:
        if x not in seen:
            seen.append(x)
    return tuple(seen)


def validate_args(parser, args):
    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if not (args.teacher_bank_dir / 'manifest.json').is_file():
        parser.error(f'教师库缺少 manifest.json: {args.teacher_bank_dir}')
    if not (args.phase1_dir / 'summary.json').is_file() or not (args.phase1_dir / 'trajectories_raw.json').is_file():
        parser.error(f'缺少 Stage 36A Phase 1 目录或关键 JSON: {args.phase1_dir}')
    if not (args.phase2_36a_dir / 'summary.json').is_file() or not (args.phase2_36a_dir / 'trajectories_raw.json').is_file():
        parser.error(f'缺少强制要求的 Stage 36A Phase 2 目录或关键 JSON: {args.phase2_36a_dir}')
    if not args.ckpt_antithetic.is_file():
        parser.error(f'--ckpt-antithetic 不存在: {args.ckpt_antithetic}')
    if not args.ckpt_m2.is_file() or not args.ckpt_m2.with_suffix('.json').is_file():
        parser.error(f'--ckpt-m2 或其配套 .json 不存在: {args.ckpt_m2}')
    if args.ridge_lambda <= 0:
        parser.error('--ridge-lambda 必须 > 0')
    try:
        args.banks_tuple = parse_banks(args.banks)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output.exists() and not args.resume:
        parser.error('输出目录已存在（如需分步续跑 36B-1 -> 36B-2 请加 --resume）')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest',
                'teacher-bank-dir', 'phase1-dir', 'phase2-36a-dir', 'ckpt-antithetic', 'ckpt-m2', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--stage31-plan', type=Path, help='Stage 31 plan.json（用于 Phase 2 样本溯源核对）')
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--banks', type=str, default='R,P,S', help='运行哪些候选库：如 R,P（36B-1）或 R,P,S（36B-2）')
    parser.add_argument('--n-phase1-eval', type=int, default=8, help='Phase 1 评估图像数（用于非泄漏固定排序基线与 Stage 37 供数）')
    parser.add_argument('--n-phase2-eval', type=int, default=16, help='Phase 2 开发验证图像数')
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
    parser.add_argument('--ridge-lambda', type=float, default=DEFAULT_RIDGE_LAMBDA)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.teacher_start = 'warm'
    validate_args(parser, args)

    fingerprints = s34.compute_fingerprints(args)
    prepared = free.prepare(args)
    splits = prepared[0]

    train_items, _ = s35.load_and_verify_action_dataset(
        args.teacher_bank_dir, args.teacher_bank_dir / 'manifest.json',
        args, fingerprints, splits, expected_role='train_only',
    )
    phase2_chosen, _ = s36a.select_phase2_confirmation_crops(
        splits, train_items, max(args.n_phase2_eval, 16), args.seed, args.stage31_plan,
    )
    phase2_names_all = [c['name'] for c in phase2_chosen]
    phase2_ceilings = _load_phase2_teacher_ceilings(args.phase2_36a_dir, phase2_chosen[:args.n_phase2_eval])

    # 在任何 GPU 评估之前现算当前命令行指定的权重与配置 SHA-256
    live_ckpt_anti_sha = base.sha256(args.ckpt_antithetic)
    live_ckpt_m2_sha = base.sha256(args.ckpt_m2)
    live_ckpt_m2_json_sha = base.sha256(args.ckpt_m2.with_suffix('.json'))
    live_p1_sum_sha = base.sha256(args.phase1_dir / 'summary.json')
    live_p1_raw_sha = base.sha256(args.phase1_dir / 'trajectories_raw.json')

    args.output.mkdir(parents=True, exist_ok=True)
    bank_dir = args.output / 'banks'
    manifest_path = bank_dir / 'bank_manifest.json'
    if args.resume and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if live_ckpt_anti_sha != manifest.get('ckpt_antithetic_sha256'):
            raise RuntimeError('--resume 校验失败：当前 --ckpt-antithetic 与旧候选库 SHA-256 不符！')
        if live_ckpt_m2_sha != manifest.get('ckpt_m2_sha256'):
            raise RuntimeError('--resume 校验失败：当前 --ckpt-m2 与旧候选库 SHA-256 不符！')
        if live_ckpt_m2_json_sha != manifest.get('ckpt_m2_json_sha256'):
            raise RuntimeError('--resume 校验失败：当前 M2 配套 .json 与旧候选库 SHA-256 不符！')
        p1_h = manifest.get('phase1_source_hashes', {})
        if p1_h.get('summary.json') != live_p1_sum_sha or p1_h.get('trajectories_raw.json') != live_p1_raw_sha:
            raise RuntimeError('--resume 校验失败：Phase 1 教师来源文件哈希与旧候选库不符！')
        for fname, exp_sha in p1_h.get('trajectories_tensors', {}).items():
            tp = args.phase1_dir / 'trajectories_tensors' / fname
            if not tp.is_file() or base.sha256(tp) != exp_sha:
                raise RuntimeError(f'--resume 校验失败：Phase 1 张量 {fname} 哈希不符！')
        for b in ALL_BANKS:
            bp = Path(manifest['banks'][b]['path'])
            if base.sha256(bp) != manifest['banks'][b]['sha256']:
                raise RuntimeError(f'--resume 校验失败：候选库 {b} 哈希不符！')
    else:
        manifest_path, manifest = build_and_save_banks(args, bank_dir, phase2_names_all)

    s31_plan_sha = (
        base.sha256(args.stage31_plan)
        if (args.stage31_plan is not None and args.stage31_plan.is_file()) else None
    )
    cfg_path = args.output / 'config.json'
    new_cfg = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'banks_tuple'},
        'protocol_version': PROTOCOL_VERSION,
        'prelocked_primary_bank': PRELOCKED_PRIMARY_BANK,
        'fingerprints': fingerprints,
        'ckpt_antithetic_sha256': live_ckpt_anti_sha,
        'ckpt_m2_sha256': live_ckpt_m2_sha,
        'ckpt_m2_json_sha256': live_ckpt_m2_json_sha,
        'phase1_source_hashes': manifest['phase1_source_hashes'],
        'phase2_source_hashes': phase2_ceilings['phase2_source_hashes'],
        'stage31_plan_sha256': s31_plan_sha,
        'bank_manifest_sha256': base.sha256(manifest_path),
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
    }
    if args.resume and cfg_path.is_file():
        old_cfg = json.loads(cfg_path.read_text())
        for key in ('protocol_version', 'fingerprints', 'ckpt_antithetic_sha256', 'ckpt_m2_sha256',
                    'ckpt_m2_json_sha256', 'phase1_source_hashes', 'phase2_source_hashes',
                    'stage31_plan_sha256', 'bank_manifest_sha256', 'ridge_lambda', 'seed',
                    'n_phase1_eval', 'n_phase2_eval'):
            if old_cfg.get(key) != new_cfg.get(key):
                raise RuntimeError(f'--resume 配置校验失败 ({key} 不一致)，拒绝混用旧目录！')
        s31.save_atomic(cfg_path, new_cfg)
    else:
        s31.save_atomic(cfg_path, new_cfg)

    print(f"[36B-Banks] sigma_med(abs u*)={manifest['sigma_med_abs_u_star']:.5f} | "
          f"rel_delta_med={manifest['rel_delta_std32_med_recorded_only']:.5f} | "
          f"P_rank={manifest['pca_diagnostics']['effective_rank']} (cum6={manifest['pca_diagnostics']['cum_explained_variance_top6']:.3f}) | "
          f"best_arms={manifest['phase1_best_arm_counts']}", flush=True)

    # 1) Phase 1 真实 3B 评估（提供严格无泄漏的 Phase 1 均值价值排序 + 泛化差距审计 + Stage 37 供数）
    p1_summary, p1_mean_v = evaluate_split(
        args, prepared, train_items,
        split_name='phase1',
        n_images=args.n_phase1_eval,
        banks_to_run=args.banks_tuple,
        manifest_path=manifest_path,
        manifest=manifest,
        split_out_dir=args.output / 'phase1_eval',
        phase1_value_orders=None,
        phase2_ceilings=None,
    )

    # 2) Phase 2 开发验证集真实 3B 评估（严格同图同裁块教师恢复率 + 独立解码器比特级回环 + Top-M Regret）
    p2_summary, _ = evaluate_split(
        args, prepared, train_items,
        split_name='phase2',
        n_images=args.n_phase2_eval,
        banks_to_run=args.banks_tuple,
        manifest_path=manifest_path,
        manifest=manifest,
        split_out_dir=args.output / 'phase2_eval',
        phase1_value_orders=p1_mean_v,
        phase2_ceilings=phase2_ceilings,
    )

    both_hard_passed = bool(
        p1_summary['protocol']['all_hard_checks_passed']
        and p2_summary['protocol']['all_hard_checks_passed']
    )

    # 顶层综合摘要（方便快速核对 Phase 1 vs Phase 2 与完整硬门控状态）
    top_summary = {
        'protocol_version': PROTOCOL_VERSION,
        'prelocked_primary_bank': PRELOCKED_PRIMARY_BANK,
        'banks_evaluated': list(args.banks_tuple),
        'bank_manifest': manifest,
        'phase1_summary_path': str(args.output / 'phase1_eval' / 'summary.json'),
        'phase2_summary_path': str(args.output / 'phase2_eval' / 'summary.json'),
        'phase1_means': p1_summary['means'],
        'phase2_means': p2_summary['means'],
        'phase2_teacher_recovery_table': p2_summary['teacher_recovery_table'],
        'phase1_all_hard_checks_passed': p1_summary['protocol']['all_hard_checks_passed'],
        'phase2_all_hard_checks_passed': p2_summary['protocol']['all_hard_checks_passed'],
        'all_hard_checks_passed': both_hard_passed,
    }
    s31.save_atomic(args.output / 'summary.json', top_summary)
    if not both_hard_passed:
        raise RuntimeError(
            f"硬门控未全部通过: phase1={p1_summary['protocol']['all_hard_checks_passed']}, "
            f"phase2={p2_summary['protocol']['all_hard_checks_passed']}"
        )
    print('STAGE 36B COMPLETE', flush=True)


if __name__ == '__main__':
    main()
