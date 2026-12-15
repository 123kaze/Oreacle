#!/usr/bin/env python3
"""第 37A 阶段：结构化联合量化操作的率失真价值学习（低成本离线可行性验证）。

核心研究问题：
  固定 Stage 36B 已验证可部署的 16 候选共享先验动作库 S（零新增候选、零修改冻结 OneDC、零重跑码流），
  直接复用已保存的 24 张原始图像（Phase 1 8 图 + Phase 2 16 图，共 24×16=384 条真实 3B 候选价值记录），
  检验轻量级图像条件化联合动作价值预测器 f_θ(H, z, μ₀, σ₀, a_k) 能否准确预测各候选的真实完整码流 RD 价值
  V_k = J_stream,3B(u_0) - J_stream,3B(u_k)，从而在 Top-4 剪枝预算下保留 Full-16 至少 80% 的真实 RD 收益
  （Phase 2 目标：完整 RD ≤ 0.32925，Regret ≤ 0.00131，Best3 教师恢复率 ≥ 40%）。

严格防泄漏与控制变量设计：
- 严格校验 Stage 36B 的 bank_manifest.json、bank_S.pt SHA-256、两划分硬门控状态及 Phase 1/2 零图像重叠；
- 明确以原始图像为统计单位（8 图 / 16 图 / 24 图），严禁把 384 个候选样本当作 384 张独立图像；
- 双协议评估：
  1) Protocol A（主外推协议 P1 → P2）：严格仅用 Phase 1（8 图）训练与内层折选轮，在 Phase 2（16 图）评估；
  2) Protocol B（24 图按原图分组 6 折交叉验证，每折 20 训 / 4 验）：汇总全 24 图 OOF 与 Phase 2 16 图 OOF，
     用于小样本可行性诊断（明确标注为探索性 CV，正式泛化留待 Stage 37B 扩充标签后的新确认集）；
- 全部归一化统计量（feat_mean/std、v_scale、Ridge 特征均值/方差）及内层 CV 选轮均严格仅在训练折内计算；
- 对比完整方法矩阵：
  - V0_rand（200 次固定随机排序）
  - V0_mean（训练集均值价值固定排序）
  - V0_greedy（训练集贪心互补固定子集）
  - V1_ridge_hz / V1_ridge（物理先验-动作交互统计量 + 闭式 Ridge，零槽位 ID 记忆）
  - V2_huber / V2_rank（轻量 ~9.3k 参数共享先验网络，输入 H+z+a_k，零槽位 ID 记忆）
  - V3_huber / V3_rank（同参数量 ~9.3k 网络，输入 H+z+prob6(μ₀,σ₀)+a_k，规范化基准 V̂_0 ≡ 0）
- 同步报告无约束 Top-M（free_topM）与等预算保留 Uniform 锚点（safe_anchor_topM，M=4 即 {k=0}+Top3 预测）
  两种剪枝模式（M ∈ {1,2,4,8,16}），以真实 3B 码流 Top-M Regret 与 Full-16 收益保留率为主指标；
- 严格区分候选试编缩减倍数（16/M）、离线回放 36B 拆项耗时（encode/decode/metric/prior + 实测预测器推理耗时）
  与后续 Stage 37B 实测部署耗时；并明确标注 M=1 离线 3B 指标不得冒充 2B 无索引协议。
"""

import argparse
import hashlib
import importlib.util
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def load_sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f'缺少依赖脚本: {filename}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s34 = load_sibling('stage34', '34_onedc_teacher_scaling.py')
s33, s32, s31, base = s34.s33, s34.s32, s34.s31, s34.base

PROTOCOL_VERSION = 'stage37a_joint_action_value_v1'
BANK_KEY = 'S'
BANK_SIZE = 16
TOPM_GRID = (1, 2, 4, 8, 16)
EPOCH_GRID = (20, 40, 80, 120)
MAX_EPOCHS = max(EPOCH_GRID)
DEFAULT_SEEDS = (231, 1231, 2231)
DEFAULT_RIDGE_LAMBDA = 50.0
DEFAULT_RANK_BETA = 0.5
DEFAULT_RANK_TAU = 0.5
TIE_EPS = 1e-6


def _sync_time(device):
    if torch.cuda.is_available() and getattr(device, 'type', None) == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _tv_l1(x):
    xf = x.detach().float()
    dx = (xf[..., :, 1:] - xf[..., :, :-1]).abs().mean()
    dy = (xf[..., 1:, :] - xf[..., :-1, :]).abs().mean()
    return float(0.5 * (dx + dy))


def _spatial_corr(a, b, eps=1e-8):
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    ac = af - af.mean()
    bc = bf - bf.mean()
    denom = float(ac.norm() * bc.norm())
    if denom < eps:
        return 0.0
    return float((ac * bc).sum() / denom)


def _save_atomic(path, obj):
    s31.save_atomic(Path(path), obj)


# ------------------------- 1. 强校验加载 Stage 36B Bank S 自包含资产 -------------------------

def load_and_verify_stage36b_s_dataset(stage36b_dir):
    """严格校验 Stage 36B 指纹与硬门控，加载 Phase 1（8 图）与 Phase 2（16 图）全部 S 库自包含数据。"""
    root = Path(stage36b_dir)
    top_p = root / 'summary.json'
    man_p = root / 'banks' / 'bank_manifest.json'
    p1_sum_p = root / 'phase1_eval' / 'summary.json'
    p2_sum_p = root / 'phase2_eval' / 'summary.json'
    p1_raw_p = root / 'phase1_eval' / 'bank_eval_raw.json'
    p2_raw_p = root / 'phase2_eval' / 'bank_eval_raw.json'
    for p in (top_p, man_p, p1_sum_p, p2_sum_p, p1_raw_p, p2_raw_p):
        if not p.is_file():
            raise FileNotFoundError(f'缺少 Stage 36B 必需文件: {p}')

    top = json.loads(top_p.read_text())
    manifest = json.loads(man_p.read_text())
    p1_sum = json.loads(p1_sum_p.read_text())
    p2_sum = json.loads(p2_sum_p.read_text())
    if not (top.get('all_hard_checks_passed', False)
            and p1_sum.get('protocol', {}).get('all_hard_checks_passed', False)
            and p2_sum.get('protocol', {}).get('all_hard_checks_passed', False)):
        raise RuntimeError('Stage 36B 两划分硬门控未全部通过，拒绝进入 Stage 37A！')
    if manifest.get('bank_size') != BANK_SIZE or BANK_KEY not in manifest.get('banks', {}):
        raise RuntimeError('Stage 36B bank_manifest.json 缺少合法的 K=16 Bank S 定义')

    bank_s_path = Path(manifest['banks'][BANK_KEY]['path'])
    if not bank_s_path.is_file():
        bank_s_path = root / 'banks' / 'bank_S.pt'
    bank_s_sha = base.sha256(bank_s_path)
    if bank_s_sha != manifest['banks'][BANK_KEY]['sha256']:
        raise RuntimeError(f'bank_S.pt SHA-256 校验失败: {bank_s_sha} != {manifest["banks"][BANK_KEY]["sha256"]}')

    def _load_split(split_name, raw_path, split_dir):
        raw = json.loads(raw_path.read_text())
        eval_rows = raw['bank_eval_rows']
        summary_rows = raw['rows']
        if len(eval_rows) != len(summary_rows):
            raise RuntimeError(f'{split_name}: bank_eval_raw 行数不一致')
        items = []
        for idx, (er, sr) in enumerate(zip(eval_rows, summary_rows, strict=True)):
            name = er['image']
            if sr['image'] != name:
                raise RuntimeError(f'{split_name}: 图像名错位 {name} vs {sr["image"]}')
            img_dir = split_dir / f'img_{idx:02d}_{Path(name).stem}'
            anc_pt_p = img_dir / 'anchors_and_baselines.pt'
            bs_pt_p = img_dir / 'bank_S_tensors.pt'
            if not (anc_pt_p.is_file() and bs_pt_p.is_file()):
                raise FileNotFoundError(f'缺少 Stage 36B 张量资产: {img_dir}')
            anc_pt = torch.load(anc_pt_p, map_location='cpu', weights_only=True)
            bs_pt = torch.load(bs_pt_p, map_location='cpu', weights_only=True)
            if anc_pt.get('image') != name or bs_pt.get('image') != name:
                raise RuntimeError(f'{split_name}: 张量图像名不符: {name}')
            if bs_pt.get('bank_sha256') != bank_s_sha:
                raise RuntimeError(f'{split_name}/{name}: bank_S_tensors.pt 指纹与 bank_S.pt 不一致')
            cf = anc_pt['causal_features']
            cands = er['banks'][BANK_KEY]['candidates']
            if len(cands) != BANK_SIZE:
                raise RuntimeError(f'{split_name}/{name}: 候选数量 != {BANK_SIZE}')

            cand_grids = bs_pt['cand_grids_16'].float()  # [16, 1, 1, 8, 8] -> squeeze to [16, 1, 8, 8]
            if cand_grids.ndim == 5:
                cand_grids = cand_grids.squeeze(1)
            if tuple(cand_grids.shape) != (BANK_SIZE, 1, 8, 8):
                raise RuntimeError(f'{split_name}/{name}: cand_grids_16 形状异常 {tuple(cand_grids.shape)}')

            rd_vec = torch.tensor([float(c['rd_stream_total']) for c in cands], dtype=torch.float32)
            v_u0 = torch.tensor([float(c['v_rd_vs_uniform_3b']) for c in cands], dtype=torch.float32)
            torch.testing.assert_close(rd_vec, bs_pt['rd_stream_total'].float(), atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(v_u0, bs_pt['v_rd_vs_uniform_3b'].float(), atol=1e-6, rtol=1e-5)

            items.append({
                'split': split_name,
                'idx': idx,
                'image': name,
                'crop_meta': er['crop_meta'],
                'h': cf['h'].float(),            # [1, 1, 32, 32]
                'z': cf['z'].float(),            # [1, 128, 8, 8]
                'prob6': cf['prob6'].float(),    # [1, 6, 8, 8]
                'feat10': cf['feat10'].float(),  # [1, 10, 8, 8]
                'cand_grids': cand_grids,        # [16, 1, 8, 8]
                'rd_stream_total': rd_vec,       # [16]
                'v_rd_vs_uniform_3b': v_u0,      # [16]
                'candidates': cands,
                'native': er['native'],
                'Base3_3B': er['Base3_3B'],
                'M2_s2_2B': sr['M2_s2_2B'],
                'Antithetic_2B': sr['Antithetic_2B'],
                'Uniform_2B': sr['Uniform_2B'],
                'prior_extract_wall_sec': float(er['Base3_3B']['prior_extract_wall_sec']),
            })
        return items

    p1_items = _load_split('phase1', p1_raw_p, root / 'phase1_eval')
    p2_items = _load_split('phase2', p2_raw_p, root / 'phase2_eval')
    if len(p1_items) != 8 or len(p2_items) != 16:
        raise RuntimeError(f'期望 Phase 1=8 图、Phase 2=16 图，实际得到 {len(p1_items)} 与 {len(p2_items)}')
    overlap = sorted({it['image'] for it in p1_items} & {it['image'] for it in p2_items})
    if overlap:
        raise RuntimeError(f'Phase 1 与 Phase 2 原始图像存在重叠: {overlap}')

    provenance = {
        'stage36b_dir': str(root),
        'stage36b_protocol_version': manifest['protocol_version'],
        'bank_S_sha256': bank_s_sha,
        'bank_manifest_sha256': base.sha256(man_p),
        'phase1_summary_sha256': base.sha256(p1_sum_p),
        'phase2_summary_sha256': base.sha256(p2_sum_p),
        'n_phase1_independent_images': len(p1_items),
        'n_phase2_independent_images': len(p2_items),
        'n_total_independent_images': len(p1_items) + len(p2_items),
        'n_total_action_records_not_independent': (len(p1_items) + len(p2_items)) * BANK_SIZE,
    }
    return p1_items, p2_items, p1_sum, p2_sum, manifest, provenance


# ------------------------- 2. V1 物理先验-动作交互特征与 V2/V3 轻量联合动作价值网络 -------------------------

def extract_physical_interaction_features(item, *, feature_mode='full'):
    """提取每张图 × 16 候选的物理统计/先验交互特征（零槽位 ID 记忆，并做相对 k=0 差分以保证 V̂_0 ≡ 0）。

    feature_mode:
      - 'action_only': 仅候选地图本身 7 维统计（std_8/32, tv_8/32, max_abs_8, l2, is_zero），零显式 H/z/prob6
      - 'hz': action_only + 显式 H_8 / z_rms / u_B0 交互（共 11 维）
      - 'full': hz + 显式 prob6(|μ₀|, log σ₀, frac_active) / u_C0 交互（共 16 维）
    """
    if feature_mode not in ('action_only', 'hz', 'full'):
        raise ValueError(f'未知 feature_mode: {feature_mode}')
    h_8 = F.adaptive_avg_pool2d(item['h'], (8, 8))   # [1, 1, 8, 8]
    p6 = item['prob6']                                # [1, 6, 8, 8]
    z_rms = item['feat10'][:, 7:8]                    # [1, 1, 8, 8]
    u_b0 = item['cand_grids'][1:2]                    # [1, 1, 8, 8]
    u_c0 = item['cand_grids'][2:3]                    # [1, 1, 8, 8]

    rows = []
    for k in range(BANK_SIZE):
        ak = item['cand_grids'][k:k + 1]              # [1, 1, 8, 8]
        ak32 = s32.expand8(ak)
        is_zero = 1.0 if float(ak.abs().max()) < 1e-6 else 0.0
        act_feats = [
            float(ak.std(unbiased=False)),
            float(ak32.std(unbiased=False)),
            _tv_l1(ak),
            _tv_l1(ak32),
            float(ak.abs().max()),
            float(ak.pow(2).mean().sqrt()),
            is_zero,
        ]
        if feature_mode == 'action_only':
            rows.append(act_feats)
            continue
        hz_feats = [
            _spatial_corr(ak, h_8),
            _spatial_corr(ak, z_rms),
            _spatial_corr(ak, u_b0),
            float((ak - u_b0).pow(2).mean().sqrt()),
        ]
        if feature_mode == 'hz':
            rows.append(act_feats + hz_feats)
            continue
        prob_feats = [
            _spatial_corr(ak, p6[:, 0:1]),   # |mu0|
            _spatial_corr(ak, p6[:, 2:3]),   # log sigma0
            _spatial_corr(ak, p6[:, 4:5]),   # frac active
            _spatial_corr(ak, u_c0),
            float((ak - u_c0).pow(2).mean().sqrt()),
        ]
        rows.append(act_feats + hz_feats + prob_feats)
    phi = torch.tensor(rows, dtype=torch.float32)  # [16, D]
    return phi - phi[0:1]                          # 规范化基准：k=0 处恒为 0 -> V̂_0 ≡ 0


def fit_predict_v1_ridge(train_items, eval_items, *, feature_mode='full',
                         use_slot_mean_bias=False, ridge_lambda=DEFAULT_RIDGE_LAMBDA):
    """V1：闭式 Ridge 价值回归（可选加训练集槽位均值偏置 V̄_k + 条件残差回归；序列化权重与缩放参数）。"""
    slot_bias = build_v0_mean_scores(train_items) if use_slot_mean_bias else torch.zeros(BANK_SIZE, dtype=torch.float32)
    slot_bias[0] = 0.0

    X_tr_list = [extract_physical_interaction_features(it, feature_mode=feature_mode) for it in train_items]
    y_tr_list = [it['v_rd_vs_uniform_3b'] - slot_bias for it in train_items]
    X_tr = torch.cat(X_tr_list, dim=0)  # [N_tr*16, D]
    y_tr = torch.cat(y_tr_list, dim=0)  # [N_tr*16]

    # X_tr 已经减过 k=0（无截距规范基准），仅做 RMS 缩放（保持 0 仍映射到 0！）
    scale = X_tr.pow(2).mean(dim=0, keepdim=True).sqrt().clamp(min=1e-6)
    Xs = (X_tr / scale).double()
    y64 = y_tr.double()
    d = Xs.shape[1]
    w64 = torch.linalg.solve(Xs.T @ Xs + float(ridge_lambda) * torch.eye(d, dtype=torch.float64), Xs.T @ y64)
    w = w64.float()

    preds = []
    infer_secs = []
    for it in eval_items:
        t0 = time.perf_counter()
        phi = extract_physical_interaction_features(it, feature_mode=feature_mode)
        v_hat = slot_bias + (phi / scale) @ w
        v_hat[0] = 0.0  # 精确满足 V̂_0 ≡ 0
        infer_secs.append(float(time.perf_counter() - t0))
        preds.append(v_hat)
    meta = {
        'feature_mode': feature_mode,
        'use_slot_mean_bias': bool(use_slot_mean_bias),
        'n_features': int(d),
        'ridge_lambda': float(ridge_lambda),
        'weight_l2_norm': float(w.norm()),
        'weights': [float(x) for x in w.tolist()],
        'feature_rms_scale': [float(x) for x in scale.squeeze(0).tolist()],
        'slot_mean_bias': [float(x) for x in slot_bias.tolist()] if use_slot_mean_bias else None,
    }
    return preds, infer_secs, meta


class JointActionValueNet(nn.Module):
    """轻量级共享先验联合动作 RD 价值预测器（9,305 参数，V2/V3 参数量完全一致，显式输入候选图 a_k）。

    取消独立 Dropout（dropout=0.0），直接以 cand_grids[0]（全零图）为参考计算：
      V̂_k = g_θ(C, a_k) - g_θ(C, a_0)
    在训练态与推理态下均严格保证 V̂_0 ≡ 0，消除图像级常数偏置，不含任何槽位 ID 查表参数。
    """

    def __init__(self, semantic_channels=128, *, use_prob=True, ctx_dim=16, hid_dim=24):
        super().__init__()
        self.use_prob = bool(use_prob)
        self.z_proj = nn.Sequential(
            nn.GroupNorm(1, semantic_channels),
            nn.Conv2d(semantic_channels, ctx_dim, kernel_size=1),
            nn.SiLU(),
        )
        # 空间上下文：h_8(1) + prob6(6) + z_proj(16) = 23 ch；动作表达：[a_k, |a_k|, a_k - avg3x3(a_k)] = 3 ch
        self.interact = nn.Sequential(
            nn.Conv2d(1 + 6 + ctx_dim + 3, hid_dim, kernel_size=3, padding=1),
            nn.GroupNorm(4, hid_dim),
            nn.SiLU(),
            nn.Conv2d(hid_dim, 16, kernel_size=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
        )
        # 全局池化 [mean(16), std(16), max(16)] + 4 维显式动作-先验摘要 = 52 维（无 Dropout，保证训练态 V̂_0≡0）
        self.head = nn.Sequential(
            nn.Linear(16 * 3 + 4, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        # 严格由训练折统计填充的归一化缓存
        self.register_buffer('h_mean', torch.zeros(1, 1, 1, 1))
        self.register_buffer('h_std', torch.ones(1, 1, 1, 1))
        self.register_buffer('prob_mean', torch.zeros(1, 6, 1, 1))
        self.register_buffer('prob_std', torch.ones(1, 6, 1, 1))
        self.register_buffer('a_scale', torch.tensor(0.05, dtype=torch.float32))
        self.register_buffer('v_scale', torch.tensor(0.005, dtype=torch.float32))

    def set_train_stats(self, train_items):
        dev = self.h_mean.device
        h8_all = torch.cat([F.adaptive_avg_pool2d(it['h'], (8, 8)) for it in train_items], dim=0)
        p6_all = torch.cat([it['prob6'] for it in train_items], dim=0)
        a_all = torch.cat([it['cand_grids'] for it in train_items], dim=0)
        v_all = torch.cat([it['v_rd_vs_uniform_3b'] for it in train_items], dim=0)
        self.h_mean.copy_(h8_all.mean(dim=(0, 2, 3), keepdim=True).to(dev))
        self.h_std.copy_(h8_all.std(dim=(0, 2, 3), unbiased=False, keepdim=True).clamp(min=1e-6).to(dev))
        self.prob_mean.copy_(p6_all.mean(dim=(0, 2, 3), keepdim=True).to(dev))
        self.prob_std.copy_(p6_all.std(dim=(0, 2, 3), unbiased=False, keepdim=True).clamp(min=1e-6).to(dev))
        self.a_scale.copy_(a_all.std(unbiased=False).clamp(min=1e-4).to(dev))
        self.v_scale.copy_(v_all.std(unbiased=False).clamp(min=1e-4).to(dev))

    def _score_batch_maps(self, h8_n, p6_n, z_ctx, a_maps):
        """对单张图的多个候选地图 a_maps [K, 1, 8, 8] 批量计算标量原始分 g_θ(C, a_k) [K]。"""
        k_num = a_maps.shape[0]
        a_n = (a_maps / self.a_scale).clamp(-10.0, 10.0)
        a_loc = a_n - F.avg_pool2d(a_n, kernel_size=3, stride=1, padding=1)
        a_feat = torch.cat((a_n, a_n.abs(), a_loc), dim=1)  # [K, 3, 8, 8]

        ctx = torch.cat((h8_n, p6_n, z_ctx), dim=1).expand(k_num, -1, -1, -1)  # [K, 23, 8, 8]
        feat = self.interact(torch.cat((ctx, a_feat), dim=1))                   # [K, 16, 8, 8]

        p_mean = feat.mean(dim=(-2, -1))
        p_std = (feat.var(dim=(-2, -1), unbiased=False) + 1e-6).sqrt()
        p_max = feat.amax(dim=(-2, -1))

        # 4 维显式动作-先验全局摘要（平滑防 NaN）
        a_std = (a_n.var(dim=(-2, -1), unbiased=False) + 1e-6).sqrt().squeeze(1)
        a_tv = 0.5 * (
            (a_n[..., :, 1:] - a_n[..., :, :-1]).abs().mean(dim=(-2, -1))
            + (a_n[..., 1:, :] - a_n[..., :-1, :]).abs().mean(dim=(-2, -1))
        ).squeeze(1)
        h_c = (h8_n - h8_n.mean(dim=(-2, -1), keepdim=True)).expand(k_num, -1, -1, -1)
        a_c = a_n - a_n.mean(dim=(-2, -1), keepdim=True)
        a_norm = (a_c.flatten(1).pow(2).sum(dim=1) + 1e-6).sqrt()
        h_norm = (h_c.flatten(1).pow(2).sum(dim=1) + 1e-6).sqrt()
        corr_h = (a_c * h_c).sum(dim=(-2, -1)).squeeze(1) / (a_norm * h_norm)
        if self.use_prob:
            s_c = (p6_n[:, 2:3] - p6_n[:, 2:3].mean(dim=(-2, -1), keepdim=True)).expand(k_num, -1, -1, -1)
            s_norm = (s_c.flatten(1).pow(2).sum(dim=1) + 1e-6).sqrt()
            corr_s = (a_c * s_c).sum(dim=(-2, -1)).squeeze(1) / (a_norm * s_norm)
        else:
            corr_s = torch.zeros_like(corr_h)

        summary = torch.stack((a_std, a_tv, corr_h, corr_s), dim=1)  # [K, 4]
        return self.head(torch.cat((p_mean, p_std, p_max, summary), dim=1)).squeeze(-1)

    def forward_norm(self, h, z, prob6, cand_grids):
        """输出规范化尺度下的预测价值 v̂_norm [K]（以 cand_grids[0]=0 为基准，训练态与推理态均严格满足 v̂[0]≡0）。"""
        h8 = F.adaptive_avg_pool2d(h.float(), z.shape[-2:])
        h8_n = ((h8 - self.h_mean) / self.h_std).clamp(-10.0, 10.0)
        if self.use_prob:
            p6_n = ((prob6.float() - self.prob_mean) / self.prob_std).clamp(-10.0, 10.0)
        else:
            p6_n = torch.zeros((1, 6, *z.shape[-2:]), device=h.device, dtype=torch.float32)
        z_ctx = self.z_proj(z.float())

        raw_scores = self._score_batch_maps(h8_n, p6_n, z_ctx, cand_grids.float())
        return raw_scores - raw_scores[0]

    def forward_physical(self, h, z, prob6, cand_grids):
        return self.forward_norm(h, z, prob6, cand_grids) * self.v_scale


def compute_joint_value_loss(v_hat_norm, v_true_norm, *, v_scale, beta_rank=0.0, rank_tau=DEFAULT_RANK_TAU):
    """物理尺度归一化后的 Huber 回归损失 + 可选图内成对排序损失（TIE_EPS 严格按物理 RD 单位判别有效对）。"""
    l_val = F.huber_loss(v_hat_norm, v_true_norm, delta=1.0)
    if float(beta_rank) <= 0.0:
        return l_val, l_val.detach(), torch.tensor(0.0, device=v_hat_norm.device)

    diff_true_norm = v_true_norm.unsqueeze(1) - v_true_norm.unsqueeze(0)   # [K, K]
    diff_true_phys = diff_true_norm * v_scale                              # 严格按真实物理 RD 单位与 TIE_EPS 比较
    diff_pred = v_hat_norm.unsqueeze(1) - v_hat_norm.unsqueeze(0)          # [K, K]
    valid = diff_true_phys.abs() > TIE_EPS
    if bool(valid.any()):
        signs = torch.sign(diff_true_phys[valid])
        logits = -signs * diff_pred[valid] / float(rank_tau)
        l_rank = F.softplus(logits).mean()
    else:
        l_rank = torch.tensor(0.0, device=v_hat_norm.device)
    return l_val + float(beta_rank) * l_rank, l_val.detach(), l_rank.detach()


# ------------------------- 3. 无学习基线（V0_rand / V0_mean / V0_greedy / V0_exact_subset）与离线真实 3B 评测 -------------------------

def build_v0_mean_scores(train_items):
    """按训练图像均值价值 V̄_k 排序（非图像自适应基线）。"""
    v_mat = torch.stack([it['v_rd_vs_uniform_3b'] for it in train_items], dim=0)
    return v_mat.mean(dim=0)  # [16]


def build_v0_greedy_subsets(train_items, *, safe_anchor=False):
    """在训练图像上贪心构造最大化联合搜索收益的固定互补子集（每个 M ∈ {1,2,4,8,16}）。"""
    rd_mat = [it['rd_stream_total'].tolist() for it in train_items]
    subsets = {}
    chosen = [0] if safe_anchor else []
    while len(chosen) < BANK_SIZE:
        best_k = None
        best_rd = math.inf
        for k in range(BANK_SIZE):
            if k in chosen:
                continue
            cand_set = chosen + [k]
            mean_rd = statistics.mean(min(row[j] for j in cand_set) for row in rd_mat)
            if mean_rd < best_rd - 1e-12:
                best_rd = mean_rd
                best_k = k
        chosen.append(int(best_k))
        if len(chosen) in TOPM_GRID:
            subsets[len(chosen)] = list(chosen)
    if 1 in TOPM_GRID and 1 not in subsets:
        subsets[1] = [0]
    return subsets


def build_v0_exact_subsets(train_items, *, safe_anchor=False):
    """在训练图像上穷举全部组合（如 C(16,4)=1820、C(16,8)=12870）求训练集精确最优固定子集。"""
    rd_t = torch.stack([it['rd_stream_total'] for it in train_items], dim=0)  # [N_tr, 16]
    subsets = {}
    for m in TOPM_GRID:
        if m == BANK_SIZE:
            subsets[m] = list(range(BANK_SIZE))
            continue
        if safe_anchor:
            if m == 1:
                subsets[m] = [0]
                continue
            combos = [(0, *c) for c in combinations(range(1, BANK_SIZE), m - 1)]
        else:
            combos = list(combinations(range(BANK_SIZE), m))
        idx_t = torch.tensor(combos, dtype=torch.long)  # [n_comb, m]
        # 向量化求每个组合在全部训练图上的平均最小 RD
        mean_rds = rd_t[:, idx_t].amin(dim=2).mean(dim=0)  # [n_comb]
        best_i = int(torch.argmin(mean_rds))
        subsets[m] = [int(k) for k in combos[best_i]]
    return subsets


def select_slots_from_scores(scores_16, m, *, safe_anchor=False):
    """给定单图 16 维预测分，返回 Top-M 槽位（safe_anchor=True 时等预算固定保留 k=0 + Top-(M-1) 非零候选）。"""
    m = int(m)
    sc = [float(x) for x in scores_16]
    if not safe_anchor:
        order = sorted(range(BANK_SIZE), key=lambda k: (-sc[k], k))
        return order[:m]
    if m == 1:
        return [0]
    non_zero = sorted(range(1, BANK_SIZE), key=lambda k: (-sc[k], k))
    return [0] + non_zero[:m - 1]


def _spearman_corr(x_vec, y_vec):
    n = len(x_vec)
    def _ranks(arr):
        order = sorted(range(n), key=lambda i: arr[i])
        rk = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(arr[order[j + 1]] - arr[order[i]]) <= 1e-12:
                j += 1
            avg_r = 0.5 * (i + j)
            for t in range(i, j + 1):
                rk[order[t]] = avg_r
            i = j + 1
        return rk
    rx = torch.tensor(_ranks(x_vec), dtype=torch.float32)
    ry = torch.tensor(_ranks(y_vec), dtype=torch.float32)
    return _spatial_corr(rx, ry)


def evaluate_predictions_on_items(eval_items, pred_scores_per_img, *, safe_anchor=False,
                                  fixed_subsets_by_m=None, infer_secs_per_img=None,
                                  best3_teacher_rd=None):
    """在真实 Stage 36B 3B 码流结果上离线复算 Top-M RD、Regret、Full-16 保留率、教师恢复率与回放耗时。"""
    n = len(eval_items)
    nat_rds = [float(it['native']['rd_stream_total']) for it in eval_items]
    nat_lps = [float(it['native']['lpips']) for it in eval_items]
    nat_dis = [float(it['native']['dists']) for it in eval_items]
    full16_rds = [float(it['rd_stream_total'].min()) for it in eval_items]
    mean_nat_rd = float(statistics.mean(nat_rds))
    mean_nat_lp = float(statistics.mean(nat_lps))
    mean_nat_di = float(statistics.mean(nat_dis))
    mean_f16_rd = float(statistics.mean(full16_rds))
    f16_gain = mean_nat_rd - mean_f16_rd
    teacher_gain = (mean_nat_rd - float(best3_teacher_rd)) if best3_teacher_rd is not None else None

    # 诊断排序相关性（次要诊断指标，不作为选模/止损门槛）
    diag_ranking = None
    if pred_scores_per_img is not None:
        pearsons, spearmans, top1_hits, top4_recalls = [], [], [], []
        for it, sc in zip(eval_items, pred_scores_per_img, strict=True):
            v_true = it['v_rd_vs_uniform_3b'].tolist()
            sc_list = [float(x) for x in sc]
            pearsons.append(_spatial_corr(torch.tensor(sc_list), torch.tensor(v_true)))
            spearmans.append(_spearman_corr(sc_list, v_true))
            true_best = int(torch.argmin(it['rd_stream_total']))
            top1_slots = select_slots_from_scores(sc_list, 1, safe_anchor=safe_anchor)
            top4_slots = select_slots_from_scores(sc_list, 4, safe_anchor=safe_anchor)
            top1_hits.append(1.0 if true_best in top1_slots else 0.0)
            top4_recalls.append(1.0 if true_best in top4_slots else 0.0)
        diag_ranking = {
            'mean_within_image_pearson': float(statistics.mean(pearsons)),
            'mean_within_image_spearman': float(statistics.mean(spearmans)),
            'top1_optimal_hit_rate': float(statistics.mean(top1_hits)),
            'top4_optimal_recall': float(statistics.mean(top4_recalls)),
        }

    by_m = {}
    per_img_rows_by_m = {}
    mean_infer_sec = float(statistics.mean(infer_secs_per_img)) if infer_secs_per_img else 0.0

    for m in TOPM_GRID:
        sel_rows = []
        regrets = []
        enc_t, dec_t, met_t, search_t, e2e_t, trials_l = [], [], [], [], [], []
        for i, it in enumerate(eval_items):
            if fixed_subsets_by_m is not None:
                slots = list(fixed_subsets_by_m[m])
            else:
                slots = select_slots_from_scores(pred_scores_per_img[i], m, safe_anchor=safe_anchor)
            cands = it['candidates']
            best_k = min(slots, key=lambda k: float(cands[k]['rd_stream_total']))
            chosen = dict(cands[best_k])
            chosen['pruned_slots'] = [int(k) for k in slots]
            chosen['selected_cand_idx'] = int(best_k)
            sel_rows.append(chosen)
            regrets.append(float(chosen['rd_stream_total']) - full16_rds[i])

            # 离线回放 Stage 36B 真实拆项耗时 + 实测预测器推理耗时（明确区分非重跑实测端到端加速）
            c_enc = sum(float(cands[k]['encode_wall_sec']) for k in slots)
            c_dec = sum(float(cands[k]['decode_wall_sec']) for k in slots)
            c_met = sum(float(cands[k]['metric_wall_sec']) for k in slots)
            c_sea = sum(float(cands[k]['cand_search_wall_sec']) for k in slots)
            inf_s = float(infer_secs_per_img[i]) if infer_secs_per_img else 0.0
            enc_t.append(c_enc)
            dec_t.append(c_dec)
            met_t.append(c_met)
            search_t.append(c_sea)
            e2e_t.append(it['prior_extract_wall_sec'] + inf_s + c_sea)
            trials_l.append(sum(int(cands[k]['trials']) for k in slots))

        mm = s33.average_metric_rows(sel_rows)
        mean_rd = float(mm['rd_stream_total'])
        mean_reg = float(statistics.mean(regrets))
        retention = float((mean_nat_rd - mean_rd) / f16_gain) if f16_gain > 1e-12 else 0.0
        rec_b3 = float((mean_nat_rd - mean_rd) / teacher_gain) if (teacher_gain is not None and teacher_gain > 1e-12) else None
        max_be = max(abs(int(r['actual_bytes']) - int(it['native']['actual_bytes'])) for r, it in zip(sel_rows, eval_items, strict=True))
        by_m[f'M{m}'] = {
            'M': int(m),
            'safe_anchor': bool(safe_anchor),
            'protocol_note': (
                '3B_offline_replay_NOT_2B_index_free' if m == 1 else '3B_offline_replay_from_stage36b'
            ),
            'candidate_eval_reduction_ratio': float(BANK_SIZE / m),
            'mean_rd_stream_total': mean_rd,
            'mean_lpips': float(mm['lpips']),
            'mean_dists': float(mm['dists']),
            'mean_actual_bytes': float(mm['actual_bytes']),
            'max_abs_byte_err': int(max_be),
            'rel_rd_gain_vs_native': float(1.0 - mean_rd / mean_nat_rd),
            'rel_lpips_gain_vs_native': float(1.0 - float(mm['lpips']) / mean_nat_lp),
            'rel_dists_gain_vs_native': float(1.0 - float(mm['dists']) / mean_nat_di),
            'mean_regret_vs_full16': mean_reg,
            'max_regret_vs_full16': float(max(regrets)),
            'retention_of_full16_rd_gain': retention,
            'rd_recovery_vs_best3': rec_b3,
            'replayed_timing_sec': {
                'predictor_infer_wall_sec': mean_infer_sec,
                'replayed_encode_wall_sec': float(statistics.mean(enc_t)),
                'replayed_decode_wall_sec': float(statistics.mean(dec_t)),
                'replayed_metric_wall_sec': float(statistics.mean(met_t)),
                'replayed_search_wall_sec': float(statistics.mean(search_t)),
                'replayed_end_to_end_wall_sec': float(statistics.mean(e2e_t)),
                'replayed_total_trials': float(statistics.mean(trials_l)),
            },
        }
        per_img_rows_by_m[f'M{m}'] = sel_rows

    return {
        'by_m': by_m,
        'ranking_diagnostics': diag_ranking,
        'per_img_rows_by_m': per_img_rows_by_m,
    }


def evaluate_random_baseline(eval_items, *, safe_anchor=False, best3_teacher_rd=None, n_perm=200, seed=37000):
    """V0_rand：200 次固定随机排列基线（同步支持 free_topM 与 safe_anchor_topM）。"""
    rng = torch.Generator().manual_seed(int(seed) + (100 if safe_anchor else 0))
    nat_rds = [float(it['native']['rd_stream_total']) for it in eval_items]
    full16_rds = [float(it['rd_stream_total'].min()) for it in eval_items]
    mean_nat_rd = float(statistics.mean(nat_rds))
    mean_f16_rd = float(statistics.mean(full16_rds))
    f16_gain = mean_nat_rd - mean_f16_rd
    teacher_gain = (mean_nat_rd - float(best3_teacher_rd)) if best3_teacher_rd is not None else None

    by_m = {}
    per_img_expected_rd_m4 = [0.0] * len(eval_items)
    for m in TOPM_GRID:
        rd_s, reg_s = [], []
        for _ in range(n_perm):
            if safe_anchor:
                if m == 1:
                    slots = [0]
                else:
                    perm_nz = (torch.randperm(BANK_SIZE - 1, generator=rng) + 1).tolist()[:m - 1]
                    slots = [0] + perm_nz
            else:
                slots = torch.randperm(BANK_SIZE, generator=rng).tolist()[:m]
            c_rds = [min(float(it['rd_stream_total'][k]) for k in slots) for it in eval_items]
            if m == 4:
                for i, v in enumerate(c_rds):
                    per_img_expected_rd_m4[i] += v / n_perm
            rd_s.append(float(statistics.mean(c_rds)))
            reg_s.append(float(statistics.mean(c - o for c, o in zip(c_rds, full16_rds, strict=True))))
        mean_rd = float(statistics.mean(rd_s))
        by_m[f'M{m}'] = {
            'M': int(m),
            'safe_anchor': bool(safe_anchor),
            'n_permutations': int(n_perm),
            'candidate_eval_reduction_ratio': float(BANK_SIZE / m),
            'mean_rd_stream_total': mean_rd,
            'std_rd_stream_total': float(statistics.pstdev(rd_s)),
            'mean_regret_vs_full16': float(statistics.mean(reg_s)),
            'std_regret_vs_full16': float(statistics.pstdev(reg_s)),
            'rel_rd_gain_vs_native': float(1.0 - mean_rd / mean_nat_rd),
            'retention_of_full16_rd_gain': float((mean_nat_rd - mean_rd) / f16_gain) if f16_gain > 1e-12 else 0.0,
            'rd_recovery_vs_best3': (
                float((mean_nat_rd - mean_rd) / teacher_gain)
                if (teacher_gain is not None and teacher_gain > 1e-12) else None
            ),
        }
    return {'by_m': by_m, 'per_img_expected_rd_m4': per_img_expected_rd_m4}


# ------------------------- 4. 轻量级网络训练（严格内层图像分组 CV 选轮，零测试泄漏） -------------------------

def _train_one_net(train_items, *, use_prob, beta_rank, rank_tau, lr, weight_decay,
                   stop_epoch, schedule_epochs, seed, device, eval_items_at_grid=None):
    """在固定余弦调度 schedule_epochs 下训练到 stop_epoch（支持一次性在 EPOCH_GRID 记录内层折验证预测）。"""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    sem_ch = int(train_items[0]['z'].shape[1])
    net = JointActionValueNet(sem_ch, use_prob=use_prob).to(device)
    net.set_train_stats(train_items)

    # 预搬运训练张量至 device（仅 8～20 图，显存 < 2MB）
    tr_gpu = [
        (
            it['h'].to(device),
            it['z'].to(device),
            it['prob6'].to(device),
            it['cand_grids'].to(device),
            (it['v_rd_vs_uniform_3b'].to(device) / net.v_scale),
        )
        for it in train_items
    ]
    ev_gpu = None
    if eval_items_at_grid is not None:
        ev_gpu = [
            (it['h'].to(device), it['z'].to(device), it['prob6'].to(device), it['cand_grids'].to(device))
            for it in eval_items_at_grid
        ]

    opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(schedule_epochs), eta_min=float(lr) * 0.05)

    rng = torch.Generator().manual_seed(int(seed) + 777)
    grid_preds = {}
    n_tr = len(tr_gpu)

    for ep in range(1, int(stop_epoch) + 1):
        net.train()
        order = torch.randperm(n_tr, generator=rng).tolist()
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for idx in order:
            h, z, p6, cg, v_n = tr_gpu[idx]
            v_hat_n = net.forward_norm(h, z, p6, cg)
            if ep == 1 and idx == order[0] and abs(float(v_hat_n[0].detach())) > 1e-7:
                raise RuntimeError(f'训练态零动作价值约束失效: v_hat_n[0]={float(v_hat_n[0].detach())}')
            loss, _, _ = compute_joint_value_loss(
                v_hat_n, v_n, v_scale=net.v_scale, beta_rank=beta_rank, rank_tau=rank_tau,
            )
            (loss / n_tr).backward()
            tot_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()

        if ev_gpu is not None and ep in EPOCH_GRID:
            net.eval()
            with torch.no_grad():
                preds_ep = [net.forward_physical(h, z, p6, cg).detach().cpu() for (h, z, p6, cg) in ev_gpu]
            grid_preds[ep] = preds_ep

    net.eval()
    return net, grid_preds


def select_epoch_via_inner_cv(train_items, *, use_prob, beta_rank, rank_tau, lr, weight_decay, seed, device):
    """严格在训练划分内部按原图做 4 折交叉验证，以 Top-4 真实 Regret 最小锁定 epoch ∈ EPOCH_GRID。"""
    n = len(train_items)
    n_folds = min(4, n)
    folds = [[] for _ in range(n_folds)]
    for i, it in enumerate(train_items):
        folds[i % n_folds].append(it)

    regrets_by_ep = {ep: [] for ep in EPOCH_GRID}
    for f_idx in range(n_folds):
        val_f = folds[f_idx]
        tr_f = [it for j in range(n_folds) if j != f_idx for it in folds[j]]
        _, grid_preds = _train_one_net(
            tr_f, use_prob=use_prob, beta_rank=beta_rank, rank_tau=rank_tau,
            lr=lr, weight_decay=weight_decay,
            stop_epoch=MAX_EPOCHS, schedule_epochs=MAX_EPOCHS,
            seed=seed + 100 * f_idx, device=device, eval_items_at_grid=val_f,
        )
        for ep in EPOCH_GRID:
            ev = evaluate_predictions_on_items(val_f, grid_preds[ep], safe_anchor=False)
            regrets_by_ep[ep].append(ev['by_m']['M4']['mean_regret_vs_full16'])

    mean_reg_by_ep = {ep: float(statistics.mean(regrets_by_ep[ep])) for ep in EPOCH_GRID}
    best_ep = min(EPOCH_GRID, key=lambda ep: (mean_reg_by_ep[ep], ep))
    return int(best_ep), mean_reg_by_ep


@torch.no_grad()
def predict_with_net(net, eval_items, device):
    net.eval()
    preds = []
    infer_secs = []
    for it in eval_items:
        h = it['h'].to(device)
        z = it['z'].to(device)
        p6 = it['prob6'].to(device)
        cg = it['cand_grids'].to(device)
        t0 = _sync_time(device)
        v_hat = net.forward_physical(h, z, p6, cg)
        elapsed = float(_sync_time(device) - t0)
        v_cpu = v_hat.detach().cpu()
        v_cpu[0] = 0.0
        preds.append(v_cpu)
        infer_secs.append(elapsed)
    return preds, infer_secs


def _bootstrap_paired_diff(vals_left, vals_right, n_boot=4000, seed=37900):
    """图像级配对 Bootstrap 95% CI（负值代表 left 优于 right）。"""
    n = len(vals_left)
    diffs = [float(a - b) for a, b in zip(vals_left, vals_right, strict=True)]
    mean_d = float(statistics.mean(diffs))
    wins = sum(1 for d in diffs if d < -1e-12)
    ties = sum(1 for d in diffs if abs(d) <= 1e-12)
    losses = sum(1 for d in diffs if d > 1e-12)
    rng = torch.Generator().manual_seed(int(seed))
    t_d = torch.tensor(diffs, dtype=torch.float64)
    idx = torch.randint(0, n, (int(n_boot), n), generator=rng)
    boot_means = t_d[idx].mean(dim=1).sort().values
    lo = float(boot_means[int(0.025 * n_boot)])
    hi = float(boot_means[int(0.975 * n_boot)])
    return {
        'n': int(n),
        'delta': mean_d,
        'ci95': [lo, hi],
        'significant_better': bool(hi < 0.0),
        'wins': int(wins),
        'ties': int(ties),
        'losses': int(losses),
        'bootstrap_resamples': int(n_boot),
    }


def _build_pred_records(eval_items, pred_scores_per_img, *, method, seed=None, fold_of_eval=None,
                        safe_anchor=False, fixed_subsets_by_m=None):
    """构建逐图完整预测与选择记录（供 predictions_raw.json 落盘诊断错误模式）。"""
    recs = []
    for i, it in enumerate(eval_items):
        true_v = [float(x) for x in it['v_rd_vs_uniform_3b'].tolist()]
        full16_rd = float(it['rd_stream_total'].min())
        true_best_k = int(torch.argmin(it['rd_stream_total']))
        pred_v = None if pred_scores_per_img is None else [float(x) for x in pred_scores_per_img[i]]
        top_slots = {}
        for m in (1, 2, 4, 8):
            if fixed_subsets_by_m is not None:
                top_slots[f'M{m}'] = [int(k) for k in fixed_subsets_by_m[m]]
            else:
                top_slots[f'M{m}'] = [int(k) for k in select_slots_from_scores(pred_v, m, safe_anchor=safe_anchor)]
        m4_slots = top_slots['M4']
        sel_k4 = min(m4_slots, key=lambda k: float(it['candidates'][k]['rd_stream_total']))
        sel_row4 = it['candidates'][sel_k4]
        sel_rd4 = float(sel_row4['rd_stream_total'])
        recs.append({
            'image': it['image'],
            'split': it['split'],
            'method': method,
            'mode': 'safe' if safe_anchor else 'free',
            'seed': int(seed) if seed is not None else None,
            'fold': int(fold_of_eval[i]) if fold_of_eval is not None else None,
            'true_values': true_v,
            'predicted_values': pred_v,
            'true_best_slot': true_best_k,
            'top_slots': top_slots,
            'top4_slots': m4_slots,
            'selected_slot': int(sel_k4),
            'selected_rd': sel_rd4,
            'selected_lpips': float(sel_row4['lpips']),
            'selected_dists': float(sel_row4['dists']),
            'selected_bytes': int(sel_row4['actual_bytes']),
            'native_bytes': int(it['native']['actual_bytes']),
            'full16_rd': full16_rd,
            'regret': float(sel_rd4 - full16_rd),
        })
    return recs


def _paired_full_bundle(items, rows_left, rows_right, *, seed=37900, rd_override_left=None, rd_override_right=None):
    """计算全部图像、Native ±8B / ±4B 共同容差、剔除最大收益图及 RD/LPIPS/DISTS 配对 95% CI。"""
    def _vec(rows, key, override=None):
        if override is not None and key == 'rd_stream_total':
            return list(override)
        return [float(r[key]) for r in rows]

    out = {}
    rd_l = _vec(rows_left, 'rd_stream_total', rd_override_left)
    rd_r = _vec(rows_right, 'rd_stream_total', rd_override_right)
    out['all_rd'] = _bootstrap_paired_diff(rd_l, rd_r, seed=seed)
    if rows_left is not None and rows_right is not None:
        out['all_lpips'] = _bootstrap_paired_diff(_vec(rows_left, 'lpips'), _vec(rows_right, 'lpips'), seed=seed + 1)
        out['all_dists'] = _bootstrap_paired_diff(_vec(rows_left, 'dists'), _vec(rows_right, 'dists'), seed=seed + 2)
        for tol in (8, 4):
            kept_idx = [
                i for i, it in enumerate(items)
                if abs(int(rows_left[i]['actual_bytes']) - int(it['native']['actual_bytes'])) <= tol
                and abs(int(rows_right[i]['actual_bytes']) - int(it['native']['actual_bytes'])) <= tol
            ]
            if kept_idx:
                out[f'native_tol{tol}B_rd'] = _bootstrap_paired_diff(
                    [rd_l[i] for i in kept_idx], [rd_r[i] for i in kept_idx], seed=seed + tol,
                )
            else:
                out[f'native_tol{tol}B_rd'] = {'n': 0}

    if len(rd_l) > 2:
        diffs = [(i, rd_l[i] - rd_r[i]) for i in range(len(rd_l))]
        max_i = min(diffs, key=lambda x: x[1])[0]
        sub_l = [rd_l[i] for i in range(len(rd_l)) if i != max_i]
        sub_r = [rd_r[i] for i in range(len(rd_r)) if i != max_i]
        ex = _bootstrap_paired_diff(sub_l, sub_r, seed=seed + 99)
        ex['excluded_max_gain_image'] = items[max_i]['image']
        out['excl_max_gain_rd'] = ex
    return out


# ------------------------- 5. 协议 A（8 训 -> 16 验）与协议 B（24 图 6 折原图分组探索性 CV） -------------------------

V1_SPECS = (
    ('V1_action_only', 'action_only', False),
    ('V1_ridge_hz', 'hz', False),
    ('V1_ridge', 'full', False),
    ('V1_slot_mean_plus_ridge', 'full', True),
)

NEURAL_SPECS = {
    'V2_huber': {'use_prob': False, 'beta_rank': 0.0},
    'V2_rank':  {'use_prob': False, 'beta_rank': DEFAULT_RANK_BETA},
    'V3_huber': {'use_prob': True,  'beta_rank': 0.0},
    'V3_rank':  {'use_prob': True,  'beta_rank': DEFAULT_RANK_BETA},
}


def run_protocol_a_p1_to_p2(args, p1_items, p2_items, best3_p2_rd, device, out_dir):
    """主外推协议：严格仅用 Phase 1（8 图）训练与内层 4 折选轮，在 Phase 2（16 图）离线评估真实 3B Top-M。"""
    results = {}
    pred_raw_records = []
    per_img_rows_m4 = {
        'native': [it['native'] for it in p2_items],
        'Base3_3B': [it['Base3_3B'] for it in p2_items],
        'Full16_S': [it['candidates'][int(torch.argmin(it['rd_stream_total']))] for it in p2_items],
    }
    per_img_rd_m4 = {k: [float(r['rd_stream_total']) for r in v] for k, v in per_img_rows_m4.items()}

    # --- V0 无学习基线（随机 / 均值 / 贪心子集 / 精确穷举最优固定子集） ---
    for mode_lbl, safe_flag in (('free', False), ('safe', True)):
        r_rand = evaluate_random_baseline(p2_items, safe_anchor=safe_flag, best3_teacher_rd=best3_p2_rd, seed=args.seed + 37000)
        results.setdefault('V0_rand', {})[mode_lbl] = {'by_m': r_rand['by_m']}
        per_img_rd_m4[f'V0_rand_{mode_lbl}'] = r_rand['per_img_expected_rd_m4']

        v_mean = build_v0_mean_scores(p1_items)
        v_mean_list = [v_mean for _ in p2_items]
        ev_mean = evaluate_predictions_on_items(p2_items, v_mean_list, safe_anchor=safe_flag, best3_teacher_rd=best3_p2_rd)
        results.setdefault('V0_mean', {})[mode_lbl] = {
            'by_m': ev_mean['by_m'],
            'ranking_diagnostics': ev_mean['ranking_diagnostics'],
            'phase1_mean_scores': v_mean.tolist(),
        }
        per_img_rows_m4[f'V0_mean_{mode_lbl}'] = ev_mean['per_img_rows_by_m']['M4']
        per_img_rd_m4[f'V0_mean_{mode_lbl}'] = [float(r['rd_stream_total']) for r in ev_mean['per_img_rows_by_m']['M4']]
        pred_raw_records.extend(_build_pred_records(p2_items, v_mean_list, method='V0_mean', safe_anchor=safe_flag))

        for sub_name, builder in (('V0_greedy', build_v0_greedy_subsets), ('V0_exact_subset', build_v0_exact_subsets)):
            sub_map = builder(p1_items, safe_anchor=safe_flag)
            ev_sub = evaluate_predictions_on_items(
                p2_items, None, safe_anchor=safe_flag, fixed_subsets_by_m=sub_map, best3_teacher_rd=best3_p2_rd,
            )
            results.setdefault(sub_name, {})[mode_lbl] = {
                'by_m': ev_sub['by_m'],
                'subsets_from_phase1': {f'M{k}': v for k, v in sub_map.items()},
            }
            per_img_rows_m4[f'{sub_name}_{mode_lbl}'] = ev_sub['per_img_rows_by_m']['M4']
            per_img_rd_m4[f'{sub_name}_{mode_lbl}'] = [float(r['rd_stream_total']) for r in ev_sub['per_img_rows_by_m']['M4']]
            pred_raw_records.extend(_build_pred_records(p2_items, None, method=sub_name, safe_anchor=safe_flag, fixed_subsets_by_m=sub_map))

    # --- V1 闭式 Ridge（纯动作统计 / H+z / 完整先验交互 / 槽位均值+条件残差） ---
    for m_name, f_mode, use_bias in V1_SPECS:
        preds, inf_s, meta = fit_predict_v1_ridge(
            p1_items, p2_items, feature_mode=f_mode, use_slot_mean_bias=use_bias, ridge_lambda=args.ridge_lambda,
        )
        results[m_name] = {'fit_meta': meta}
        for mode_lbl, safe_flag in (('free', False), ('safe', True)):
            ev = evaluate_predictions_on_items(
                p2_items, preds, safe_anchor=safe_flag, infer_secs_per_img=inf_s, best3_teacher_rd=best3_p2_rd,
            )
            results[m_name][mode_lbl] = {'by_m': ev['by_m'], 'ranking_diagnostics': ev['ranking_diagnostics']}
            per_img_rows_m4[f'{m_name}_{mode_lbl}'] = ev['per_img_rows_by_m']['M4']
            per_img_rd_m4[f'{m_name}_{mode_lbl}'] = [float(r['rd_stream_total']) for r in ev['per_img_rows_by_m']['M4']]
            pred_raw_records.extend(_build_pred_records(p2_items, preds, method=m_name, safe_anchor=safe_flag))

    # --- V2 / V3 轻量共享先验价值网络（3 独立种子 + 预锁定 s0 单模型 + 3 种子分数集成） ---
    ckpt_dir = Path(out_dir) / 'checkpoints_p1_to_p2'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    param_counts = {}
    for m_name, spec in NEURAL_SPECS.items():
        use_prob = spec['use_prob']
        beta_rank = float(args.rank_beta) if spec['beta_rank'] > 0 else 0.0
        best_ep, inner_cv_reg = select_epoch_via_inner_cv(
            p1_items, use_prob=use_prob, beta_rank=beta_rank, rank_tau=args.rank_tau,
            lr=args.lr, weight_decay=args.weight_decay, seed=args.seed, device=device,
        )
        seed_runs = []
        seed_preds_all = []
        seed_inf_all = []
        per_img_seed_m4 = {'free': [], 'safe': []}
        for s_idx, sd in enumerate(args.seeds_tuple):
            net, _ = _train_one_net(
                p1_items, use_prob=use_prob, beta_rank=beta_rank, rank_tau=args.rank_tau,
                lr=args.lr, weight_decay=args.weight_decay,
                stop_epoch=best_ep, schedule_epochs=MAX_EPOCHS, seed=sd, device=device,
            )
            if m_name not in param_counts:
                param_counts[m_name] = int(sum(p.numel() for p in net.parameters()))
            preds, inf_s = predict_with_net(net, p2_items, device)
            seed_preds_all.append(preds)
            seed_inf_all.append(inf_s)
            s34.atomic_torch_save({
                'method': m_name, 'seed': int(sd), 'locked_epoch': int(best_ep),
                'use_prob': use_prob, 'beta_rank': beta_rank,
                'state_dict': {k: v.cpu() for k, v in net.state_dict().items()},
            }, ckpt_dir / f'{m_name}_s{s_idx}.pt')

            run_entry = {'seed': int(sd)}
            for mode_lbl, safe_flag in (('free', False), ('safe', True)):
                ev = evaluate_predictions_on_items(
                    p2_items, preds, safe_anchor=safe_flag, infer_secs_per_img=inf_s, best3_teacher_rd=best3_p2_rd,
                )
                run_entry[mode_lbl] = {'by_m': ev['by_m'], 'ranking_diagnostics': ev['ranking_diagnostics']}
                per_img_seed_m4[mode_lbl].append([float(r['rd_stream_total']) for r in ev['per_img_rows_by_m']['M4']])
                if s_idx == 0:
                    # 预锁定单模型部署代表（s0，不挑验证集最优种子）
                    per_img_rows_m4[f'{m_name}_s0_{mode_lbl}'] = ev['per_img_rows_by_m']['M4']
                    per_img_rd_m4[f'{m_name}_s0_{mode_lbl}'] = [float(r['rd_stream_total']) for r in ev['per_img_rows_by_m']['M4']]
                pred_raw_records.extend(_build_pred_records(p2_items, preds, method=m_name, seed=sd, safe_anchor=safe_flag))
            seed_runs.append(run_entry)

        # 3 种子分数集成（真正可部署的单一集成预测器，真实累计 3 种子推理耗时）
        ens_preds = [
            torch.stack([seed_preds_all[si][i] for si in range(len(args.seeds_tuple))], dim=0).mean(dim=0)
            for i in range(len(p2_items))
        ]
        ens_inf = [
            float(sum(seed_inf_all[si][i] for si in range(len(args.seeds_tuple))))
            for i in range(len(p2_items))
        ]

        agg = {
            'n_params': param_counts[m_name],
            'locked_epoch_via_phase1_inner_cv': int(best_ep),
            'phase1_inner_cv_m4_regret_by_epoch': {str(k): v for k, v in inner_cv_reg.items()},
            'per_seed': seed_runs,
            'prelocked_deploy_s0': seed_runs[0],
            'ensemble_3seed': {},
        }
        for mode_lbl, safe_flag in (('free', False), ('safe', True)):
            agg[mode_lbl] = _aggregate_seed_evals([sr[mode_lbl] for sr in seed_runs])
            ev_ens = evaluate_predictions_on_items(
                p2_items, ens_preds, safe_anchor=safe_flag, infer_secs_per_img=ens_inf, best3_teacher_rd=best3_p2_rd,
            )
            agg['ensemble_3seed'][mode_lbl] = {'by_m': ev_ens['by_m'], 'ranking_diagnostics': ev_ens['ranking_diagnostics']}
            per_img_rows_m4[f'{m_name}_ens3_{mode_lbl}'] = ev_ens['per_img_rows_by_m']['M4']
            per_img_rd_m4[f'{m_name}_ens3_{mode_lbl}'] = [float(r['rd_stream_total']) for r in ev_ens['per_img_rows_by_m']['M4']]
            pred_raw_records.extend(_build_pred_records(p2_items, ens_preds, method=f'{m_name}_ens3', safe_anchor=safe_flag))

            # 三种子稳定性均值（用于训练稳定性统计，非单部署模型）
            per_img_rd_m4[f'{m_name}_{mode_lbl}'] = [
                float(statistics.mean(per_img_seed_m4[mode_lbl][si][i] for si in range(len(args.seeds_tuple))))
                for i in range(len(p2_items))
            ]
        results[m_name] = agg

    # 关键配对 Bootstrap 95% CI（锁定 Top-4，覆盖全样本 + Native ±8B/±4B + 去最大收益图 + LPIPS/DISTS）
    pair_specs = [
        ('V3_rank_ens3_free', 'native'),
        ('V3_rank_ens3_free', 'Base3_3B'),
        ('V3_rank_ens3_free', 'V0_mean_free'),
        ('V3_rank_ens3_free', 'V0_greedy_free'),
        ('V3_rank_ens3_free', 'V0_exact_subset_free'),
        ('V3_rank_ens3_free', 'V0_rand_free'),
        ('V3_rank_ens3_free', 'V1_action_only_free'),
        ('V3_rank_ens3_free', 'V1_ridge_free'),
        ('V3_rank_ens3_free', 'V2_rank_ens3_free'),
        ('V3_rank_ens3_free', 'V3_huber_ens3_free'),
        ('V3_rank_ens3_safe', 'V3_rank_ens3_free'),
        ('V3_rank_ens3_safe', 'native'),
        ('V3_rank_ens3_safe', 'Base3_3B'),
        ('V3_rank_s0_free', 'native'),
        ('V3_rank_s0_free', 'Base3_3B'),
        ('V3_rank_s0_free', 'V0_exact_subset_free'),
        ('V3_rank_free', 'native'),
        ('V3_rank_free', 'Base3_3B'),
        ('V3_rank_free', 'V0_mean_free'),
        ('V3_rank_free', 'V0_exact_subset_free'),
        ('V3_rank_free', 'V2_rank_free'),
        ('V1_ridge_free', 'V1_action_only_free'),
        ('V1_ridge_free', 'V0_mean_free'),
        ('V1_ridge_free', 'V0_exact_subset_free'),
        ('V1_slot_mean_plus_ridge_free', 'V0_mean_free'),
        ('V1_slot_mean_plus_ridge_free', 'V0_exact_subset_free'),
        ('V1_slot_mean_plus_ridge_free', 'Base3_3B'),
    ]
    paired_m4 = {}
    for idx, (l, r) in enumerate(pair_specs):
        if l not in per_img_rd_m4 or r not in per_img_rd_m4:
            continue
        paired_m4[f'{l}__{r}'] = _paired_full_bundle(
            p2_items,
            per_img_rows_m4.get(l),
            per_img_rows_m4.get(r),
            seed=args.seed + 37900 + idx * 10,
            rd_override_left=per_img_rd_m4[l],
            rd_override_right=per_img_rd_m4[r],
        )

    proto_a = {
        'description': 'Primary out-of-sample split under frozen Bank S: train strictly on Phase 1 (8 images), evaluate on Phase 2 (16 outside-teacher-bank dev-val images)',
        'n_train_images': len(p1_items),
        'n_eval_images': len(p2_items),
        'best3_teacher_rd_ref': float(best3_p2_rd),
        'methods': results,
        'paired_m4_full': paired_m4,
        'param_counts': param_counts,
    }
    return proto_a, pred_raw_records


def _aggregate_seed_evals(eval_list):
    """对多种子评估字典按 M 计算均值与标准差。"""
    out_m = {}
    for m in TOPM_GRID:
        mk = f'M{m}'
        entries = [e['by_m'][mk] for e in eval_list]
        agg_e = {'M': int(m), 'n_seeds': len(entries), 'candidate_eval_reduction_ratio': float(BANK_SIZE / m)}
        for key in (
            'mean_rd_stream_total', 'mean_lpips', 'mean_dists', 'mean_actual_bytes',
            'rel_rd_gain_vs_native', 'rel_lpips_gain_vs_native', 'rel_dists_gain_vs_native',
            'mean_regret_vs_full16', 'retention_of_full16_rd_gain', 'rd_recovery_vs_best3',
        ):
            vals = [e[key] for e in entries if e.get(key) is not None]
            if vals:
                agg_e[key] = float(statistics.mean(vals))
                agg_e[f'{key}_std'] = float(statistics.pstdev(vals))
        agg_e['max_abs_byte_err'] = int(max(e['max_abs_byte_err'] for e in entries))
        t_keys = entries[0]['replayed_timing_sec'].keys()
        agg_e['replayed_timing_sec'] = {
            tk: float(statistics.mean(e['replayed_timing_sec'][tk] for e in entries))
            for tk in t_keys
        }
        out_m[mk] = agg_e

    rk_out = None
    if all(e.get('ranking_diagnostics') is not None for e in eval_list):
        rk_out = {
            k: float(statistics.mean(e['ranking_diagnostics'][k] for e in eval_list))
            for k in eval_list[0]['ranking_diagnostics']
        }
    return {'by_m': out_m, 'ranking_diagnostics': rk_out}


def run_protocol_b_24img_cv(args, p1_items, p2_items, best3_p2_rd, device):
    """补充协议 B：24 张独立原图按图像分组 6 折交叉验证（每折 20 训 / 4 验），报告全 24 图 OOF 与 Phase 2 16 图 OOF。"""
    all_items = list(p1_items) + list(p2_items)  # 24 unique images; index 0..7=P1, 8..23=P2
    n_tot = len(all_items)
    n_folds = 6
    # 确定性分层交叉分组：确保每折均为 4 图且不泄漏原图
    rng = torch.Generator().manual_seed(int(args.seed) + 37600)
    perm = torch.randperm(n_tot, generator=rng).tolist()
    fold_of = [0] * n_tot
    for pos, img_i in enumerate(perm):
        fold_of[img_i] = pos % n_folds

    fold_image_lists = [
        [all_items[i]['image'] for i in range(n_tot) if fold_of[i] == f]
        for f in range(n_folds)
    ]

    p2_indices = list(range(len(p1_items), n_tot))
    results_24 = {}
    results_p2_oof = {}
    per_img_m4_24 = {
        'native': [float(it['native']['rd_stream_total']) for it in all_items],
        'Base3_3B': [float(it['Base3_3B']['rd_stream_total']) for it in all_items],
        'Full16_S': [float(it['rd_stream_total'].min()) for it in all_items],
    }

    # --- V0_rand ---
    for mode_lbl, safe_flag in (('free', False), ('safe', True)):
        r24 = evaluate_random_baseline(all_items, safe_anchor=safe_flag, seed=args.seed + 37100)
        rp2 = evaluate_random_baseline(p2_items, safe_anchor=safe_flag, best3_teacher_rd=best3_p2_rd, seed=args.seed + 37100)
        results_24.setdefault('V0_rand', {})[mode_lbl] = {'by_m': r24['by_m']}
        results_p2_oof.setdefault('V0_rand', {})[mode_lbl] = {'by_m': rp2['by_m']}
        per_img_m4_24[f'V0_rand_{mode_lbl}'] = r24['per_img_expected_rd_m4']

    # --- V0_mean（逐折 OOF 预测分） ---
    oof_v0_mean = [None] * n_tot
    for f in range(n_folds):
        tr_f = [all_items[i] for i in range(n_tot) if fold_of[i] != f]
        v_m = build_v0_mean_scores(tr_f)
        for i in range(n_tot):
            if fold_of[i] == f:
                oof_v0_mean[i] = v_m
    for mode_lbl, safe_flag in (('free', False), ('safe', True)):
        ev24 = evaluate_predictions_on_items(all_items, oof_v0_mean, safe_anchor=safe_flag)
        evp2 = evaluate_predictions_on_items(
            p2_items, [oof_v0_mean[i] for i in p2_indices], safe_anchor=safe_flag, best3_teacher_rd=best3_p2_rd,
        )
        results_24.setdefault('V0_mean', {})[mode_lbl] = {'by_m': ev24['by_m'], 'ranking_diagnostics': ev24['ranking_diagnostics']}
        results_p2_oof.setdefault('V0_mean', {})[mode_lbl] = {'by_m': evp2['by_m'], 'ranking_diagnostics': evp2['ranking_diagnostics']}
        per_img_m4_24[f'V0_mean_{mode_lbl}'] = [float(r['rd_stream_total']) for r in ev24['per_img_rows_by_m']['M4']]

    # --- V0_greedy & V0_exact_subset（逐折在训练折求固定子集，映射到验证折） ---
    pred_raw_records_b = []
    for sub_name, builder in (('V0_greedy', build_v0_greedy_subsets), ('V0_exact_subset', build_v0_exact_subsets)):
        for mode_lbl, safe_flag in (('free', False), ('safe', True)):
            fold_subsets = {}
            for f in range(n_folds):
                tr_f = [all_items[i] for i in range(n_tot) if fold_of[i] != f]
                fold_subsets[f] = builder(tr_f, safe_anchor=safe_flag)

            def _eval_fold_subset(subset_indices, best3_ref=None, record_raw=False):
                sub_items = [all_items[i] for i in subset_indices]
                nat_rds = [float(it['native']['rd_stream_total']) for it in sub_items]
                f16_rds = [float(it['rd_stream_total'].min()) for it in sub_items]
                mean_nat = float(statistics.mean(nat_rds))
                f16_gain = mean_nat - float(statistics.mean(f16_rds))
                t_gain = (mean_nat - float(best3_ref)) if best3_ref is not None else None
                out_m = {}
                m4_rds = []
                for m in TOPM_GRID:
                    sel_rows, regs = [], []
                    enc_t, dec_t, met_t, sea_t, e2e_t, tri_l = [], [], [], [], [], []
                    for idx_local, orig_i in enumerate(subset_indices):
                        it = all_items[orig_i]
                        slots = fold_subsets[fold_of[orig_i]][m]
                        cands = it['candidates']
                        bk = min(slots, key=lambda k: float(cands[k]['rd_stream_total']))
                        sel_rows.append(cands[bk])
                        regs.append(float(cands[bk]['rd_stream_total']) - f16_rds[idx_local])
                        c_sea = sum(float(cands[k]['cand_search_wall_sec']) for k in slots)
                        enc_t.append(sum(float(cands[k]['encode_wall_sec']) for k in slots))
                        dec_t.append(sum(float(cands[k]['decode_wall_sec']) for k in slots))
                        met_t.append(sum(float(cands[k]['metric_wall_sec']) for k in slots))
                        sea_t.append(c_sea)
                        e2e_t.append(it['prior_extract_wall_sec'] + c_sea)
                        tri_l.append(sum(int(cands[k]['trials']) for k in slots))
                        if record_raw and m == 4:
                            sel_r = cands[bk]
                            pred_raw_records_b.append({
                                'image': it['image'], 'split': it['split'], 'method': sub_name,
                                'mode': mode_lbl, 'seed': None, 'fold': int(fold_of[orig_i]),
                                'true_values': [float(x) for x in it['v_rd_vs_uniform_3b'].tolist()],
                                'predicted_values': None,
                                'true_best_slot': int(torch.argmin(it['rd_stream_total'])),
                                'top4_slots': [int(k) for k in slots],
                                'selected_slot': int(bk),
                                'selected_rd': float(sel_r['rd_stream_total']),
                                'selected_bytes': int(sel_r['actual_bytes']),
                                'native_bytes': int(it['native']['actual_bytes']),
                                'full16_rd': f16_rds[idx_local],
                                'regret': float(sel_r['rd_stream_total']) - f16_rds[idx_local],
                            })
                    if m == 4:
                        m4_rds = [float(r['rd_stream_total']) for r in sel_rows]
                    mm = s33.average_metric_rows(sel_rows)
                    m_rd = float(mm['rd_stream_total'])
                    max_be = max(abs(int(r['actual_bytes']) - int(all_items[orig_i]['native']['actual_bytes']))
                                 for r, orig_i in zip(sel_rows, subset_indices, strict=True))
                    out_m[f'M{m}'] = {
                        'M': int(m), 'safe_anchor': bool(safe_flag),
                        'protocol_note': ('3B_offline_replay_NOT_2B_index_free' if m == 1 else '3B_offline_replay_from_stage36b'),
                        'candidate_eval_reduction_ratio': float(BANK_SIZE / m),
                        'mean_rd_stream_total': m_rd,
                        'mean_lpips': float(mm['lpips']),
                        'mean_dists': float(mm['dists']),
                        'mean_actual_bytes': float(mm['actual_bytes']),
                        'max_abs_byte_err': int(max_be),
                        'mean_regret_vs_full16': float(statistics.mean(regs)),
                        'max_regret_vs_full16': float(max(regs)),
                        'rel_rd_gain_vs_native': float(1.0 - m_rd / mean_nat),
                        'retention_of_full16_rd_gain': float((mean_nat - m_rd) / f16_gain) if f16_gain > 1e-12 else 0.0,
                        'rd_recovery_vs_best3': float((mean_nat - m_rd) / t_gain) if (t_gain and t_gain > 1e-12) else None,
                        'replayed_timing_sec': {
                            'predictor_infer_wall_sec': 0.0,
                            'replayed_encode_wall_sec': float(statistics.mean(enc_t)),
                            'replayed_decode_wall_sec': float(statistics.mean(dec_t)),
                            'replayed_metric_wall_sec': float(statistics.mean(met_t)),
                            'replayed_search_wall_sec': float(statistics.mean(sea_t)),
                            'replayed_end_to_end_wall_sec': float(statistics.mean(e2e_t)),
                            'replayed_total_trials': float(statistics.mean(tri_l)),
                        },
                    }
                return {'by_m': out_m}, m4_rds

            ev24_g, m4_24_g = _eval_fold_subset(list(range(n_tot)), best3_ref=None, record_raw=True)
            evp2_g, _ = _eval_fold_subset(p2_indices, best3_ref=best3_p2_rd, record_raw=False)
            results_24.setdefault(sub_name, {})[mode_lbl] = ev24_g
            results_p2_oof.setdefault(sub_name, {})[mode_lbl] = evp2_g
            per_img_m4_24[f'{sub_name}_{mode_lbl}'] = m4_24_g

    # --- V1 闭式 Ridge（纯动作统计 / H+z / 完整先验交互 / 槽位均值+条件残差，逐折 OOF） ---
    for m_name, f_mode, use_bias in V1_SPECS:
        oof_preds = [None] * n_tot
        oof_inf = [0.0] * n_tot
        fold_metas = []
        for f in range(n_folds):
            tr_f = [all_items[i] for i in range(n_tot) if fold_of[i] != f]
            val_idx = [i for i in range(n_tot) if fold_of[i] == f]
            val_f = [all_items[i] for i in val_idx]
            pr, inf_s, f_meta = fit_predict_v1_ridge(
                tr_f, val_f, feature_mode=f_mode, use_slot_mean_bias=use_bias, ridge_lambda=args.ridge_lambda,
            )
            fold_metas.append({'fold': f, **f_meta})
            for orig_i, p_vec, s_val in zip(val_idx, pr, inf_s, strict=True):
                oof_preds[orig_i] = p_vec
                oof_inf[orig_i] = s_val
        results_24[m_name] = {'fold_fit_metas': fold_metas}
        results_p2_oof[m_name] = {'fold_fit_metas': fold_metas}
        for mode_lbl, safe_flag in (('free', False), ('safe', True)):
            ev24 = evaluate_predictions_on_items(all_items, oof_preds, safe_anchor=safe_flag, infer_secs_per_img=oof_inf)
            evp2 = evaluate_predictions_on_items(
                p2_items, [oof_preds[i] for i in p2_indices], safe_anchor=safe_flag,
                infer_secs_per_img=[oof_inf[i] for i in p2_indices], best3_teacher_rd=best3_p2_rd,
            )
            results_24[m_name][mode_lbl] = {'by_m': ev24['by_m'], 'ranking_diagnostics': ev24['ranking_diagnostics']}
            results_p2_oof[m_name][mode_lbl] = {'by_m': evp2['by_m'], 'ranking_diagnostics': evp2['ranking_diagnostics']}
            per_img_m4_24[f'{m_name}_{mode_lbl}'] = [float(r['rd_stream_total']) for r in ev24['per_img_rows_by_m']['M4']]
            pred_raw_records_b.extend(_build_pred_records(all_items, oof_preds, method=m_name, fold_of_eval=fold_of, safe_anchor=safe_flag))

    # --- V2 / V3 轻量网络（6 折 × 3 种子 OOF；每折内部 4 折 CV 锁轮，严格零验证折泄漏） ---
    for m_name, spec in NEURAL_SPECS.items():
        use_prob = spec['use_prob']
        beta_rank = float(args.rank_beta) if spec['beta_rank'] > 0 else 0.0
        fold_locked_epochs = []
        for f in range(n_folds):
            tr_f = [all_items[i] for i in range(n_tot) if fold_of[i] != f]
            ep_f, _ = select_epoch_via_inner_cv(
                tr_f, use_prob=use_prob, beta_rank=beta_rank, rank_tau=args.rank_tau,
                lr=args.lr, weight_decay=args.weight_decay, seed=args.seed + 1000 * f, device=device,
            )
            fold_locked_epochs.append(int(ep_f))

        seed_evals_24 = {'free': [], 'safe': []}
        seed_evals_p2 = {'free': [], 'safe': []}
        per_img_seed_m4 = {'free': [], 'safe': []}
        oof_preds_by_seed = []
        oof_inf_by_seed = []
        for sd in args.seeds_tuple:
            oof_preds = [None] * n_tot
            oof_inf = [0.0] * n_tot
            for f in range(n_folds):
                tr_f = [all_items[i] for i in range(n_tot) if fold_of[i] != f]
                val_idx = [i for i in range(n_tot) if fold_of[i] == f]
                val_f = [all_items[i] for i in val_idx]
                net, _ = _train_one_net(
                    tr_f, use_prob=use_prob, beta_rank=beta_rank, rank_tau=args.rank_tau,
                    lr=args.lr, weight_decay=args.weight_decay,
                    stop_epoch=fold_locked_epochs[f], schedule_epochs=MAX_EPOCHS,
                    seed=sd + 17 * f, device=device,
                )
                pr, inf_s = predict_with_net(net, val_f, device)
                for orig_i, p_vec, s_val in zip(val_idx, pr, inf_s, strict=True):
                    oof_preds[orig_i] = p_vec
                    oof_inf[orig_i] = s_val
            oof_preds_by_seed.append(oof_preds)
            oof_inf_by_seed.append(oof_inf)

            for mode_lbl, safe_flag in (('free', False), ('safe', True)):
                ev24 = evaluate_predictions_on_items(all_items, oof_preds, safe_anchor=safe_flag, infer_secs_per_img=oof_inf)
                evp2 = evaluate_predictions_on_items(
                    p2_items, [oof_preds[i] for i in p2_indices], safe_anchor=safe_flag,
                    infer_secs_per_img=[oof_inf[i] for i in p2_indices], best3_teacher_rd=best3_p2_rd,
                )
                seed_evals_24[mode_lbl].append({'by_m': ev24['by_m'], 'ranking_diagnostics': ev24['ranking_diagnostics']})
                seed_evals_p2[mode_lbl].append({'by_m': evp2['by_m'], 'ranking_diagnostics': evp2['ranking_diagnostics']})
                per_img_seed_m4[mode_lbl].append([float(r['rd_stream_total']) for r in ev24['per_img_rows_by_m']['M4']])
                pred_raw_records_b.extend(_build_pred_records(all_items, oof_preds, method=m_name, seed=sd, fold_of_eval=fold_of, safe_anchor=safe_flag))

        ens_oof = [
            torch.stack([oof_preds_by_seed[si][i] for si in range(len(args.seeds_tuple))], dim=0).mean(dim=0)
            for i in range(n_tot)
        ]
        ens_inf = [
            float(sum(oof_inf_by_seed[si][i] for si in range(len(args.seeds_tuple))))
            for i in range(n_tot)
        ]

        results_24[m_name] = {'fold_locked_epochs': fold_locked_epochs, 'ensemble_3seed': {}}
        results_p2_oof[m_name] = {'fold_locked_epochs': fold_locked_epochs, 'ensemble_3seed': {}}
        for mode_lbl, safe_flag in (('free', False), ('safe', True)):
            results_24[m_name][mode_lbl] = _aggregate_seed_evals(seed_evals_24[mode_lbl])
            results_p2_oof[m_name][mode_lbl] = _aggregate_seed_evals(seed_evals_p2[mode_lbl])
            ev24_e = evaluate_predictions_on_items(all_items, ens_oof, safe_anchor=safe_flag, infer_secs_per_img=ens_inf)
            evp2_e = evaluate_predictions_on_items(
                p2_items, [ens_oof[i] for i in p2_indices], safe_anchor=safe_flag,
                infer_secs_per_img=[ens_inf[i] for i in p2_indices], best3_teacher_rd=best3_p2_rd,
            )
            results_24[m_name]['ensemble_3seed'][mode_lbl] = {'by_m': ev24_e['by_m'], 'ranking_diagnostics': ev24_e['ranking_diagnostics']}
            results_p2_oof[m_name]['ensemble_3seed'][mode_lbl] = {'by_m': evp2_e['by_m'], 'ranking_diagnostics': evp2_e['ranking_diagnostics']}
            per_img_m4_24[f'{m_name}_ens3_{mode_lbl}'] = [float(r['rd_stream_total']) for r in ev24_e['per_img_rows_by_m']['M4']]
            per_img_m4_24[f'{m_name}_{mode_lbl}'] = [
                float(statistics.mean(per_img_seed_m4[mode_lbl][si][i] for si in range(len(args.seeds_tuple))))
                for i in range(n_tot)
            ]

    pair_specs = [
        ('V3_rank_ens3_free', 'native'),
        ('V3_rank_ens3_free', 'Base3_3B'),
        ('V3_rank_ens3_free', 'V0_mean_free'),
        ('V3_rank_ens3_free', 'V0_greedy_free'),
        ('V3_rank_ens3_free', 'V0_exact_subset_free'),
        ('V3_rank_ens3_free', 'V0_rand_free'),
        ('V3_rank_ens3_free', 'V1_action_only_free'),
        ('V3_rank_ens3_free', 'V1_ridge_free'),
        ('V3_rank_ens3_free', 'V2_rank_ens3_free'),
        ('V3_rank_ens3_free', 'V3_huber_ens3_free'),
        ('V3_rank_ens3_safe', 'V3_rank_ens3_free'),
        ('V1_ridge_free', 'V1_action_only_free'),
        ('V1_ridge_free', 'V0_exact_subset_free'),
        ('V1_slot_mean_plus_ridge_free', 'V0_mean_free'),
        ('V1_slot_mean_plus_ridge_free', 'V0_exact_subset_free'),
    ]
    paired_m4_24 = {
        f'{l}__{r}': _bootstrap_paired_diff(per_img_m4_24[l], per_img_m4_24[r], seed=args.seed + 37950 + idx)
        for idx, (l, r) in enumerate(pair_specs)
        if l in per_img_m4_24 and r in per_img_m4_24
    }

    proto_b = {
        'description': (
            'Exploratory fixed-bank predictor CV (6-fold image-grouped on 24 images, 20 train / 4 val per fold). '
            'IMPORTANT: Phase 1 (8 images) participated in constructing frozen Bank S, so 24-img OOF is exploratory predictor CV '
            'under fixed Bank S, NOT end-to-end zero-leakage generalization; P2 16-img OOF is the primary supplementary view.'
        ),
        'n_total_images': n_tot,
        'n_folds': n_folds,
        'fold_images': fold_image_lists,
        'oof_24img_methods': results_24,
        'oof_phase2_16img_subset_methods': results_p2_oof,
        'paired_m4_rd_24img': paired_m4_24,
    }
    return proto_b, pred_raw_records_b


# ------------------------- 6. CLI 与总入口 -------------------------

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage36b-dir', type=Path, required=True, help='Stage 36B 输出目录（含 banks/phase1_eval/phase2_eval）')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=str, default='231,1231,2231')
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--ridge-lambda', type=float, default=DEFAULT_RIDGE_LAMBDA)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--rank-beta', type=float, default=DEFAULT_RANK_BETA)
    parser.add_argument('--rank-tau', type=float, default=DEFAULT_RANK_TAU)
    parser.add_argument('--device', type=str, default='auto', choices=('auto', 'cpu', 'cuda'))
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.seeds_tuple = tuple(int(x.strip()) for x in args.seeds.split(',') if x.strip())
    if len(args.seeds_tuple) < 1:
        parser.error('--seeds 至少需要 1 个随机种子')

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    t_all0 = time.perf_counter()
    p1_items, p2_items, p1_sum, p2_sum, manifest, provenance = load_and_verify_stage36b_s_dataset(args.stage36b_dir)
    best3_p2_rd = float(p2_sum['phase2_teacher_ceilings_ref']['Best3_Tmax']['rd_stream_total'])
    nat_p2_rd = float(p2_sum['means']['native']['rd_stream_total'])
    f16_p2_rd = float(p2_sum['means']['Bank_S_3B']['rd_stream_total'])
    b3_p2_rd = float(p2_sum['means']['Base3_3B']['rd_stream_total'])

    args.output.mkdir(parents=True, exist_ok=True)
    _save_atomic(args.output / 'config.json', {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'seeds_tuple'},
        'seeds_list': list(args.seeds_tuple),
        'protocol_version': PROTOCOL_VERSION,
        'bank_key': BANK_KEY,
        'bank_size': BANK_SIZE,
        'epoch_grid': list(EPOCH_GRID),
        'device_resolved': str(device),
        'provenance': provenance,
    })

    print(f"[37A] Loaded verified Stage 36B Bank S: P1={len(p1_items)} imgs, P2={len(p2_items)} imgs | "
          f"P2 refs: Native={nat_p2_rd:.6f}, Base3={b3_p2_rd:.6f}, Full16_S={f16_p2_rd:.6f}, Best3_Oracle={best3_p2_rd:.6f} | "
          f"device={device}", flush=True)

    proto_a, preds_raw_a = run_protocol_a_p1_to_p2(args, p1_items, p2_items, best3_p2_rd, device, args.output)
    # 协议 A 完成后立即原子落盘，避免后续 CV 异常丢失结果
    _save_atomic(args.output / 'protocol_a_summary.json', proto_a)
    _save_atomic(args.output / 'protocol_a_predictions_raw.json', {'records': preds_raw_a})
    print('[37A] Protocol A 已原子落盘，开始 Protocol B (24-img 6-fold exploratory CV)...', flush=True)

    proto_b, preds_raw_b = run_protocol_b_24img_cv(args, p1_items, p2_items, best3_p2_rd, device)
    _save_atomic(args.output / 'predictions_raw.json', {
        'protocol_a_p1_to_p2': preds_raw_a,
        'protocol_b_24img_6fold_cv': preds_raw_b,
    })

    wall_sec = float(time.perf_counter() - t_all0)
    summary = {
        'protocol': {
            'protocol_version': PROTOCOL_VERSION,
            'bank_key': BANK_KEY,
            'bank_size': BANK_SIZE,
            'topm_grid': list(TOPM_GRID),
            'primary_budget_M': 4,
            'primary_targets_phase2_m4': {
                'target_retention_of_full16_ge': 0.80,
                'target_rd_le': float(nat_p2_rd - 0.80 * (nat_p2_rd - f16_p2_rd)),
                'target_regret_le': float(0.20 * (nat_p2_rd - f16_p2_rd)),
                'target_teacher_recovery_ge': 0.40,
            },
            'phase2_refs': {
                'native_rd': nat_p2_rd,
                'Base3_3B_rd': b3_p2_rd,
                'Full16_S_3B_rd': f16_p2_rd,
                'Best3_Oracle_rd': best3_p2_rd,
            },
            'provenance': provenance,
            'total_wall_sec': wall_sec,
            'notes': [
                'M=1 metrics replay 3B streams (2B scale + 1B index) and must NOT be reported as 2B index-free deployment.',
                'Replayed timings sum Stage 36B per-candidate timings + measured predictor inference; true deployed speedup is measured in Stage 37B.',
                'Protocol B (24-img OOF) is exploratory predictor CV under fixed Bank S (Phase 1 8 imgs built Bank S); NOT end-to-end zero-leakage generalization.',
                'Phase 2 remains dev-validation; Kodak/CLIC and 20 DIV2K dev-val remain untouched.',
            ],
        },
        'protocol_a_p1_to_p2': proto_a,
        'protocol_b_24img_6fold_cv': proto_b,
    }
    _save_atomic(args.output / 'summary.json', summary)

    # 打印精简对照表（Protocol A & Protocol B Top-4）
    all_methods_order = (
        'V0_rand', 'V0_mean', 'V0_greedy', 'V0_exact_subset',
        'V1_action_only', 'V1_ridge_hz', 'V1_ridge', 'V1_slot_mean_plus_ridge',
        'V2_huber', 'V2_rank', 'V3_huber', 'V3_rank',
    )
    print('\n=== [37A Protocol A: P1(8) -> P2(16)] Top-4 (free / safe) ===', flush=True)
    for m_name in all_methods_order:
        ef = proto_a['methods'][m_name]['free']['by_m']['M4']
        es = proto_a['methods'][m_name]['safe']['by_m']['M4']
        extra = ''
        if 'ensemble_3seed' in proto_a['methods'][m_name]:
            ee = proto_a['methods'][m_name]['ensemble_3seed']['free']['by_m']['M4']
            extra = f" | ens3: RD={ee['mean_rd_stream_total']:.5f} ret={ee['retention_of_full16_rd_gain']*100:5.1f}%"
        print(f"  {m_name:24s} | free: RD={ef['mean_rd_stream_total']:.5f} reg={ef['mean_regret_vs_full16']:.5f} ret={ef['retention_of_full16_rd_gain']*100:5.1f}% rec={ef['rd_recovery_vs_best3']*100:4.1f}% "
              f"| safe: RD={es['mean_rd_stream_total']:.5f} ret={es['retention_of_full16_rd_gain']*100:5.1f}%{extra}", flush=True)

    print('\n=== [37A Protocol B: Exploratory 24-img 6-fold CV (OOF P2 16-img subset)] Top-4 (free / safe) ===', flush=True)
    for m_name in all_methods_order:
        ef = proto_b['oof_phase2_16img_subset_methods'][m_name]['free']['by_m']['M4']
        es = proto_b['oof_phase2_16img_subset_methods'][m_name]['safe']['by_m']['M4']
        extra = ''
        if 'ensemble_3seed' in proto_b['oof_phase2_16img_subset_methods'][m_name]:
            ee = proto_b['oof_phase2_16img_subset_methods'][m_name]['ensemble_3seed']['free']['by_m']['M4']
            extra = f" | ens3: RD={ee['mean_rd_stream_total']:.5f} ret={ee['retention_of_full16_rd_gain']*100:5.1f}%"
        print(f"  {m_name:24s} | free: RD={ef['mean_rd_stream_total']:.5f} reg={ef['mean_regret_vs_full16']:.5f} ret={ef['retention_of_full16_rd_gain']*100:5.1f}% rec={ef['rd_recovery_vs_best3']*100:4.1f}% "
              f"| safe: RD={es['mean_rd_stream_total']:.5f} ret={es['retention_of_full16_rd_gain']*100:5.1f}%{extra}", flush=True)
    print(f'STAGE 37A COMPLETE ({wall_sec:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
