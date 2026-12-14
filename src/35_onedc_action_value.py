#!/usr/bin/env python3
"""第 35 阶段（审核修订版）：量化动作率失真价值学习（Action RD Value）— 三阶段门控验证（35A / 35B / 35C）。

核心创新：
  不再直接回归噪声较大的单图最优量化地图 u*，而是利用编解码共享先验预测每个 8×8 网格执行离散量化动作
  a_i ∈ {-ε, 0, +ε} 的分项感知/码率代价 (ΔL_i, ΔD_i, ΔR_i) 与联合率失真价值：
      V_i(a_i) = -[w_L ΔL_i(a_i) + w_D ΔD_i(a_i) + λ ΔR_i(a_i)],   V_i(0) ≡ 0
  再通过显式正收益门控决策规则（正负动作均 <= 0 或零收益并列时严格不动作）生成零侧信道空间量化增量。

已纳入全部 7 项审核修正：
1. 统一学习率轨迹：CV 与最终训练共享同一 schedule_steps（默认 200），最终训练仅在 locked_step 停止。
2. 修正 Oracle 门控顺序：先筛选同时通过 0B/2B 门槛的候选策略，再从中择优；并在独立训练确认子集上复核。
3. 公平随机动作对照：与胜出 Oracle 策略严格匹配激活格点数、正负动作数与幅度（3 种子置换空间位置），并保存逐图结果。
4. 零动作严格等价：delta_u == 0 时精确返回 u_base（避免重复 clamp/center 扰动底座），并在真实 OneDC 码流上断言
   零初始化 Stage 35 模型比特级复现 Antithetic 码流。
5. 35B 真实 RD 选检查点：先用 4 折内部 CV（按原图名分组，杜绝同图跨折）筛出前 K 个监督候选步数，
   再在内部留出训练图上用真实 2B 完整码流 RD 锁定最终早停步数（绝不触碰开发集）。
6. 策略超参随权重 buffer 持久化、校验训练库 role=='train_only'、修正 Spearman 并列平均排名。
7. 如实统计总部署参数量（冻结底座 13,953 + 新增头，近似参数量匹配），并校验 checkpoint 重载后码流一致。
"""

import argparse
from contextlib import contextmanager
import importlib.util
import json
import math
from pathlib import Path
import shutil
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


s34 = load_sibling('stage34', '34_onedc_teacher_scaling.py')
s33, s32b, s32, s31, v2, free, fit, base, rate, spatial = (
    s34.s33, s34.s32b, s34.s32, s34.s31, s34.v2, s34.free, s34.fit, s34.base,
    s34.s33.rate, s34.s31.spatial,
)

METHODS = ('M0', 'M1', 'M2', 'M3')
METHOD_SPECS = {
    'M0': {'use_prob': False, 'objective': 'map_mse'},
    'M1': {'use_prob': False, 'objective': 'action_value'},
    'M2': {'use_prob': True, 'objective': 'map_mse'},
    'M3': {'use_prob': True, 'objective': 'action_value'},
}
POLICY_MODES = ('argmax_gated', 'soft_gated')


# ------------------------- 1. 因果概率先验摘要与正收益门控决策规则 -------------------------

def extract_prob_summary_6ch(mu0, sigma0, grid_hw=(8, 8), scale_min=0.11):
    """将解码端共享初始高斯先验 (mu0, sigma0) 压缩为 6 通道物理统计摘要并池化至 8×8。"""
    mu_f = mu0.detach().float()
    sig_f = sigma0.detach().float().clamp(min=scale_min)
    log_sig = torch.log(sig_f)
    feats_32 = torch.cat((
        mu_f.abs().mean(dim=1, keepdim=True),
        mu_f.std(dim=1, unbiased=False, keepdim=True),
        log_sig.mean(dim=1, keepdim=True),
        log_sig.std(dim=1, unbiased=False, keepdim=True),
        (sig_f > (scale_min + 1e-3)).float().mean(dim=1, keepdim=True),
        log_sig.amax(dim=1, keepdim=True),
    ), dim=1)
    return F.adaptive_avg_pool2d(feats_32, grid_hw)


def action_values_to_delta_u(v_minus, v_plus, *, eps=0.03, eta=0.5, top_k=0, mode='argmax_gated', tau=1e-3):
    """将物理尺度动作价值 (V(-ε), V(+ε)) 转为 8×8 局部量化增量 Δu（V(0)≡0）。

    - 正负动作价值均 <= 0 或并列时，局部增量严格为 0.00000；
    - 仅在中心化前的局部决策上保持零动作，后续整图零均值投影可能间接平移非活跃格。
    """
    vm = v_minus.float()
    vp = v_plus.float()
    best_v = torch.maximum(vm, vp)
    pos_mask = (best_v > 0.0)

    if top_k > 0:
        B, C, H, W = best_v.shape
        k_eff = min(int(top_k), H * W)
        flat = best_v.reshape(B, -1)
        topk_mask = torch.zeros_like(flat, dtype=torch.bool)
        if k_eff > 0:
            _, idx = torch.topk(flat, k=k_eff, dim=1, largest=True, sorted=False)
            topk_mask.scatter_(1, idx, True)
        active_mask = pos_mask & topk_mask.reshape(B, C, H, W)
    else:
        active_mask = pos_mask

    if mode == 'argmax_gated':
        choose_plus = active_mask & (vp > vm)
        choose_minus = active_mask & (vm > vp)
        return float(eta) * float(eps) * (choose_plus.float() - choose_minus.float())
    if mode == 'soft_gated':
        if tau <= 0:
            raise ValueError(f'tau 必须 > 0，收到 {tau}')
        logits = torch.stack((vm, torch.zeros_like(vm), vp), dim=-1) / float(tau)
        probs = torch.softmax(logits, dim=-1)
        return active_mask.float() * float(eta) * float(eps) * (probs[..., 2] - probs[..., 0])
    raise ValueError(f'未知动作决策模式: {mode}')


def compose_residual_grid8(u_base, delta_u, clamp_val=0.5):
    """按样本精确保护零动作恒等性：若某样本 delta_u 全零，则原样返回 u_base（不重复 clamp/center）。"""
    ub = u_base.float()
    du = delta_u.float()
    is_zero = (du.abs().amax(dim=(-3, -2, -1), keepdim=True) == 0.0)
    updated = free.centered((ub + du).clamp(-clamp_val, clamp_val))
    return torch.where(is_zero, ub, updated)


def matched_random_delta_u(delta_u_ref, seed):
    """严格匹配参考动作图的激活格点数、正负动作数与幅度，仅随机打乱空间位置（8×8 置换）。"""
    rng = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(delta_u_ref.shape[-2] * delta_u_ref.shape[-1], generator=rng).to(delta_u_ref.device)
    return delta_u_ref.flatten(2).index_select(2, perm).reshape_as(delta_u_ref)


# ------------------------- 2. 近似参数量匹配的统一预测头与编解码部署封装 -------------------------

class ActionOrMapHead(nn.Module):
    """2×2 统一骨架（M0=M2=15,681p，M1=M3=15,846p，差 165p 为 6 通道动作输出头，属近似参数量匹配）。

    策略超参 (mode_id, eta, top_k, tau) 均以 buffer 形式存入 state_dict，重载 safetensors 即可独立复现码流。
    """

    def __init__(self, semantic_channels, *, use_prob, objective, width=32,
                 alpha=8.0, clamp_val=0.5, eps=0.03,
                 lpips_weight=1.0, dists_weight=1.0, rate_weight=1.8):
        super().__init__()
        if objective not in ('map_mse', 'action_value'):
            raise ValueError(objective)
        self.use_prob = bool(use_prob)
        self.objective = str(objective)
        self.width = int(width)
        self.alpha = float(alpha)
        self.clamp_val = float(clamp_val)
        self.eps = float(eps)
        self.out_channels = 1 if self.objective == 'map_mse' else 6

        self.semantic = nn.Sequential(
            nn.GroupNorm(1, semantic_channels),
            nn.Conv2d(semantic_channels, self.width, 1),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(self.width + 7, self.width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.width, self.out_channels, 1),
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

        self.register_buffer('prob_mean', torch.zeros(1, 6, 1, 1))
        self.register_buffer('prob_std', torch.ones(1, 6, 1, 1))
        self.register_buffer('comp_scales', torch.ones(3))
        self.register_buffer('rd_weights', torch.tensor([float(lpips_weight), float(dists_weight), float(rate_weight)]))
        # 持久化策略配置：[mode_id, eta, top_k, tau, eps]
        self.register_buffer('policy_buf', torch.tensor([0.0, 0.5, 0.0, 1e-3, float(eps)], dtype=torch.float32))

    def set_prob_norm(self, mean_6, std_6):
        self.prob_mean.copy_(mean_6.reshape(1, 6, 1, 1).to(self.prob_mean.device))
        self.prob_std.copy_(std_6.clamp(min=1e-6).reshape(1, 6, 1, 1).to(self.prob_std.device))

    def set_comp_scales(self, s_lpips, s_dists, s_rate):
        self.comp_scales.copy_(torch.tensor(
            [max(float(s_lpips), 1e-7), max(float(s_dists), 1e-7), max(float(s_rate), 1e-7)],
            device=self.comp_scales.device,
        ))

    def set_policy(self, mode, eta, top_k, tau=1e-3):
        if mode not in POLICY_MODES:
            raise ValueError(f'未知策略模式: {mode}')
        self.policy_buf.copy_(torch.tensor(
            [float(POLICY_MODES.index(mode)), float(eta), float(int(top_k)), float(tau), float(self.eps)],
            device=self.policy_buf.device, dtype=torch.float32,
        ))

    def get_policy_cfg(self):
        b = self.policy_buf.detach().cpu().tolist()
        return {'mode': POLICY_MODES[int(round(b[0]))], 'eta': float(b[1]),
                'top_k': int(round(b[2])), 'tau': float(b[3]), 'eps': float(b[4])}

    def _trunk(self, h, z, prob6=None):
        with torch.autocast(device_type=z.device.type, enabled=False):
            features = self.semantic(z.detach().float())
            h_grid = F.adaptive_avg_pool2d(h.float(), z.shape[-2:])
            if self.use_prob:
                if prob6 is None:
                    raise ValueError('use_prob=True 必须提供解码端因果 6 通道概率摘要 prob6')
                p_norm = ((prob6.detach().float() - self.prob_mean) / self.prob_std).clamp(-10.0, 10.0)
            else:
                p_norm = torch.zeros((h_grid.shape[0], 6, *h_grid.shape[-2:]), device=h_grid.device, dtype=torch.float32)
            return self.fusion(torch.cat((h_grid, p_norm, features), dim=1))

    def forward_norm_components(self, h, z, prob6=None):
        if self.objective != 'action_value':
            raise RuntimeError('仅 action_value 头支持 forward_norm_components')
        raw = self._trunk(h, z, prob6)
        return raw.reshape(raw.shape[0], 3, 2, raw.shape[-2], raw.shape[-1])

    def forward_physical_action_values(self, h, z, prob6=None):
        norm_c = self.forward_norm_components(h, z, prob6)
        phys_c = norm_c * self.comp_scales.view(1, 3, 1, 1, 1)
        weighted = phys_c * self.rd_weights.view(1, 3, 1, 1, 1)
        delta_j = weighted.sum(dim=1)
        return -delta_j[:, 0:1], -delta_j[:, 1:2], phys_c, norm_c

    def forward_delta_grid8(self, h, z, prob6=None):
        if self.objective == 'map_mse':
            raw = torch.tanh(self._trunk(h, z, prob6))
            coarse = 0.5 * (raw - raw.mean(dim=(-2, -1), keepdim=True))
            return free.centered((self.alpha * coarse).clamp(-self.clamp_val, self.clamp_val))
        v_minus, v_plus, _, _ = self.forward_physical_action_values(h, z, prob6)
        cfg = self.get_policy_cfg()
        return action_values_to_delta_u(
            v_minus, v_plus, eps=cfg['eps'], eta=cfg['eta'], top_k=cfg['top_k'],
            mode=cfg['mode'], tau=cfg['tau'],
        )


class ComposedDeployHead(nn.Module):
    """完整零侧信道部署头：冻结 Antithetic 底座 + Stage 35 残差/动作价值头。"""

    def __init__(self, base_net, delta_net, scale_min=0.11, scale_max=64.0):
        super().__init__()
        self.base_net = base_net.requires_grad_(False).eval()
        self.delta_net = delta_net.eval()
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)

    @torch.no_grad()
    def _compose(self, h, z, mu0=None, sigma0=None, prob6=None):
        u_base = s32b.head_grid8(self.base_net, h, z, 'hz').detach().float()
        if prob6 is None and self.delta_net.use_prob:
            if mu0 is None or sigma0 is None:
                raise RuntimeError('M2/M3 部署前向缺少因果 (mu0, sigma0)')
            prob6 = extract_prob_summary_6ch(mu0, sigma0, grid_hw=z.shape[-2:], scale_min=self.scale_min)
        du = self.delta_net.forward_delta_grid8(h, z, prob6).detach().float()
        return compose_residual_grid8(u_base, du, clamp_val=self.delta_net.clamp_val), du

    @torch.no_grad()
    def forward_grid8(self, h, z, mu0=None, sigma0=None, prob6=None):
        return self._compose(h, z, mu0, sigma0, prob6)[0]

    @torch.no_grad()
    def forward(self, h, z, mu0=None, sigma0=None, prob6=None):
        grid, du = self._compose(h, z, mu0, sigma0, prob6)
        offset = s32.expand8(grid)
        # 原版 GainHead 在上采样之后裁剪。零动作必须复用其精确的浮点计算顺序。
        zero = (du == 0).all(dim=(-2, -1), keepdim=True)
        if bool(zero.any()):
            offset = torch.where(zero, self.base_net(h, z, 'hz'), offset)
        return offset


class CausalPriorAllocation:
    """支持 (h, z, mu0, sigma0) 的零侧信道真实编解码封装：encode 与 _decompress 走同一因果路径。"""

    def __init__(self, codec, lut, control, scale=0):
        self.codec = codec
        self.control = control
        step = spatial.Step('entropy', scale, 0)
        self.prior = spatial.SpatialPrior(codec, step, lut)
        self.offset = None

    @contextmanager
    def attach(self):
        captured = {'z': None, 'params': None}

        def cap_z(_layer, _args, output):
            captured['z'] = output[1].detach()

        def cap_params(_layer, _args, output):
            captured['params'] = output.detach()

        original = spatial.make_delta
        scale_min = float(getattr(self.codec.gaussian_encoder, 'scale_min', 0.11))
        scale_max = float(getattr(self.codec.gaussian_encoder, 'scale_max', 64.0))

        def get_delta(proxy, config, like):
            if captured['z'] is None or captured['params'] is None:
                raise RuntimeError('步长计算前未捕获到解码端共享 z_semantic 或 y_prior_fusion params')
            h = original(proxy, spatial.Step('entropy', 0, 256), like.float()).log2()
            scales_0_raw, means_0 = self.codec.separate_prior(captured['params'])
            mu0 = means_0.detach().float()
            sigma0 = scales_0_raw.detach().float().clamp(min=scale_min, max=scale_max)
            self.offset = self.control(h, captured['z'], mu0=mu0, sigma0=sigma0)
            if self.offset.shape != proxy.shape:
                raise ValueError(f'量化图尺寸错误: {tuple(self.offset.shape)} != {tuple(proxy.shape)}')
            return torch.exp2(self.offset.float() + config.scale_q8 / 256).to(like.dtype)

        h1 = self.codec.hyper_dec.register_forward_hook(cap_z)
        h2 = self.codec.y_prior_fusion.register_forward_hook(cap_params)
        try:
            with patch.object(spatial, 'make_delta', new=get_delta), self.prior.attach():
                yield self
        finally:
            h1.remove()
            h2.remove()


@torch.no_grad()
def measure_causal_compact(args, exp, label, deploy_head, overhead):
    """使用 CausalPriorAllocation 执行真实落盘 0B/2B 编码、解码回环与比特级 verify_trace 校验。"""
    def encode_fn(scale):
        alloc = CausalPriorAllocation(exp.codec, exp.lut, deploy_head, scale)
        with patch.object(exp.codec.enc, 'forward', return_value=exp.source[1]), \
             alloc.attach(), exp.model.network_context_manager:
            body, _ = exp.codec.encode(exp.ref, exp.source[0], 512, 512)
        return s31.pack_compact(scale, body, overhead), alloc.prior.trace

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

    dec_alloc = CausalPriorAllocation(exp.codec, exp.lut, deploy_head, parsed_scale)
    with dec_alloc.attach():
        rgb = exp.model.decode(stream=body)
    rate.verify_trace(trace, dec_alloc.prior.trace)

    row = exp.score(rgb, body, overhead)
    if path.stat().st_size != row['actual_bytes']:
        raise RuntimeError('落盘文件长度不符')
    delta = trace['delta'].float()
    ref_trace = exp.encode('uniform', None, scale)[1]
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


# ------------------------- 3. 动作缓存加载、角色强校验与分组辅助 -------------------------

def load_and_verify_action_dataset(teacher_dir, manifest_path, args, fingerprints, splits, *, expected_role=None):
    """加载教师库并严格校验 role / action_order / eps / baseline_grid / 损失权重 / 标签口径。"""
    manifest = json.loads(manifest_path.read_text())
    dev = expected_role == 'dev_eval_only_NEVER_TRAIN'
    if expected_role is not None and manifest.get('role') != expected_role:
        raise RuntimeError(f'教师库角色不符 ({teacher_dir}): 期望 {expected_role}，实际 {manifest.get("role")}')

    role = 'dev_eval_only_NEVER_TRAIN' if dev else 'train_only'
    if manifest.get('role') != role or manifest.get('fingerprints') != fingerprints:
        raise ValueError(f'{teacher_dir}: 教师库角色或指纹不符')
    files = manifest['files']
    n = len(files)
    if n != manifest['n_samples'] or not n or len(set(files)) != n:
        raise ValueError('教师清单长度或唯一性异常')
    if dev:
        names = [r['name'] for r in splits['calibration'] if r['name'] in free.HEAD_IMAGES][:n]
        if names != manifest['images'] or len(names) != n:
            raise ValueError('开发教师图片越界或不匹配')
        plan = [(name, None, None) for name in names]
    else:
        plan = [[r['name'], x, y] for r, x, y in fit.choose_crops(splits['train'], 512, n, args.seed + 33000)]
        if n != 64 or plan != manifest['plan'] or len({r[0] for r in plan}) != n:
            raise ValueError('要求 64 张互异的 DIV2K 训练原图，且裁块与 Stage 34 完全一致')
    items = []
    for idx, (fn, (name, x, y)) in enumerate(zip(files, plan, strict=True)):
        prefix = 'dev_' if dev else ''
        if fn != f'{prefix}{idx:02d}_{Path(name).stem}.pt':
            raise ValueError(f'教师文件与计划不符: {fn}')
        pt = torch.load(teacher_dir / fn, map_location='cpu', weights_only=True)
        meta = pt['meta']
        if (meta.get('role', 'train_only') != ('dev_eval_only' if dev else 'train_only')
                or meta['idx'] != idx or meta['crop_size'] != 512 or meta['seed'] != args.seed):
            raise ValueError(f'{fn}: 教师角色、索引、尺寸或随机种子不符')
        prov = meta.get('provenance', {})
        if prov.get('source') == 'stage33_migrated' and (
                not prov.get('stage33_config_verified') or prov.get('verified_against_fingerprints') != fingerprints):
            raise ValueError(f'{fn}: 迁移来源未校验')
        ok, reason = s34.validate_teacher_cache(
            pt, expected_name=name, expected_x=x, expected_y=y,
            expected_crop_seed=args.seed if dev else args.seed + 33001 + idx, fingerprints=fingerprints,
            require_actions=True, allow_stage33_migration=False,
        )
        if not ok:
            raise RuntimeError(f'教师缓存 {fn} 校验失败: {reason}')

        at = pt['action_trace']
        if at.get('action_order') != ['minus', 'plus']:
            raise RuntimeError(f'{fn}: action_order 不符: {at.get("action_order")}')
        if at.get('coordinate_order') != 'row_major':
            raise RuntimeError(f'{fn}: coordinate_order 不符: {at.get("coordinate_order")}')
        if at.get('eps') != args.fd_eps:
            raise RuntimeError(f'{fn}: action_trace eps 不符')
        if at.get('protocol') != 'fixed_s0' or at.get('rate_kind') != 'estimated_bpp_hard_y':
            raise RuntimeError(f'{fn}: 动作口径字段异常: protocol={at.get("protocol")} rate_kind={at.get("rate_kind")}')
        expected_perturbation = {
            'grid_shape': [1, 1, 8, 8], 'mode': 'single_coord_add_minus_eps_before_expand8_centered',
            'eps': args.fd_eps, 'upsample': 'bilinear_32x32_align_corners_false_then_zero_mean',
        }
        if at.get('distortion_kind') != 'float_rgb01' or at.get('perturbation') != expected_perturbation:
            raise ValueError(f'{fn}: 失真或动作扰动口径不符')
        for component in ('lpips', 'dists', 'rate', 'total'):
            expected = at['probes'][component].float() - float(at['baseline'][component])
            torch.testing.assert_close(at['deltas'][component].float(), expected, atol=2e-7, rtol=0)
        torch.testing.assert_close(at['baseline_grid'].float(), pt['base_grid'].float(), rtol=0, atol=0)
        at_w = at.get('weights', {})
        for wk, exp_v in (('lpips_weight', args.lpips_weight), ('dists_weight', args.dists_weight), ('rate_weight', args.rate_weight)):
            if at_w.get(wk) != exp_v:
                raise RuntimeError(f'{fn}: action_trace 权重 {wk} 不符')

        # 校验零动作恒等性：compose_residual_grid8(u_base, 0) 必须严格等于 u_base
        u_base_f = pt['base_grid'].float()
        u_zero_chk = compose_residual_grid8(u_base_f, torch.zeros_like(u_base_f))
        if not torch.equal(u_zero_chk, u_base_f):
            raise RuntimeError(f'{fn}: 零动作未能严格复现 base_grid！')

        d_lp = at['deltas']['lpips'].float().reshape(1, 8, 8, 2).permute(0, 3, 1, 2)
        d_di = at['deltas']['dists'].float().reshape(1, 8, 8, 2).permute(0, 3, 1, 2)
        d_rt = at['deltas']['rate'].float().reshape(1, 8, 8, 2).permute(0, 3, 1, 2)
        d_tot = at['deltas']['total'].float().reshape(1, 8, 8, 2).permute(0, 3, 1, 2)
        rebuilt_tot = args.lpips_weight * d_lp + args.dists_weight * d_di + args.rate_weight * d_rt
        if float((rebuilt_tot - d_tot).abs().max()) > 2e-7:
            raise RuntimeError(f'{fn}: action_trace 分项加权和与 total 不一致！')

        cf = pt['causal_features']
        prob6 = extract_prob_summary_6ch(cf['mu0'], cf['sigma0'], grid_hw=cf['z'].shape[-2:], scale_min=0.11)
        delta_comp = torch.stack((d_lp, d_di, d_rt), dim=1)
        v_minus = -d_tot[:, 0:1]
        v_plus = -d_tot[:, 1:2]
        delta_u_target = free.centered(pt['u_teacher_ls'].float() - u_base_f)

        items.append({
            'file': fn, 'meta': meta, 'name': meta['name'],
            'h': cf['h'].float(), 'z': cf['z'], 'prob6': prob6,
            'base_grid': u_base_f, 'u_teacher_ls': pt['u_teacher_ls'].float(),
            'delta_u_target': delta_u_target, 'delta_comp': delta_comp,
            'v_minus': v_minus, 'v_plus': v_plus, 'stream_evals': pt['stream_evals'],
        })
    return items, manifest


def build_image_grouped_folds(items, n_folds=4):
    """严格按原图名分组切分 K 折，保证同一源图像的不同裁块绝不跨训练/验证折。"""
    groups = {}
    for idx, it in enumerate(items):
        groups.setdefault(it['name'], []).append(idx)
    group_names = list(groups.keys())
    k_eff = min(int(n_folds), len(group_names))
    if k_eff < 2:
        raise ValueError(f'唯一源图像数量不足以切分交叉验证折: {len(group_names)}')
    folds = [[] for _ in range(k_eff)]
    for g_idx, gname in enumerate(group_names):
        folds[g_idx % k_eff].extend(groups[gname])
    return folds


def summarize_action_dataset(items, rate_weight):
    vm = torch.cat([it['v_minus'].flatten() for it in items])
    vp = torch.cat([it['v_plus'].flatten() for it in items])
    dc = torch.cat([it['delta_comp'] for it in items], dim=0)
    n = int(vm.numel())
    best_minus = (vm > 0) & (vm > vp)
    best_plus = (vp > 0) & (vp > vm)
    best_zero = ~(best_minus | best_plus)
    nonlin = float((vm + vp).abs().mean() / (vm.abs().mean() + vp.abs().mean() + 1e-12))
    corr_mp = float(torch.corrcoef(torch.stack((vm, vp)))[0, 1]) if n > 1 else 0.0
    return {
        'label_protocol': 'fixed_s0',
        'label_rate_kind': 'estimated_bpp_hard_y',
        'label_distortion_kind': 'float_rgb01',
        'n_images': len(items),
        'unique_source_images': len({it['name'] for it in items}),
        'n_cells': n,
        'best_action_frac': {
            'minus_eps': float(best_minus.float().mean()),
            'zero_keep': float(best_zero.float().mean()),
            'plus_eps': float(best_plus.float().mean()),
        },
        'sign_structure_frac': {
            'both_positive': float(((vm > 0) & (vp > 0)).float().mean()),
            'both_nonpositive': float(((vm <= 0) & (vp <= 0)).float().mean()),
            'opposite_sign': float(((vm * vp) < 0).float().mean()),
        },
        'nonlinearity_ratio': nonlin,
        'corr_v_minus_v_plus': corr_mp,
        'v_minus_stats': {'mean': float(vm.mean()), 'std': float(vm.std()), 'p95': float(vm.quantile(0.95)), 'p05': float(vm.quantile(0.05))},
        'v_plus_stats': {'mean': float(vp.mean()), 'std': float(vp.std()), 'p95': float(vp.quantile(0.95)), 'p05': float(vp.quantile(0.05))},
        'component_std': {
            'delta_lpips': float(dc[:, 0].std()),
            'delta_dists': float(dc[:, 1].std()),
            'delta_rate': float(dc[:, 2].std()),
            'weighted_delta_rate': float((rate_weight * dc[:, 2]).std()),
        },
    }


# ------------------------- 4. Phase 35A：Action Value Oracle 门控验证 + 匹配随机对照 + 独立确认 -------------------------

def load_base(args, prepared):
    from safetensors.torch import load_file
    channels = prepared[1].codec_model.hyper_dec.feat_in[0].out_channels
    net = s31.GainHead(channels, grid=8, alpha=8.0).to(prepared[2])
    net.load_state_dict(load_file(args.ckpt_antithetic), strict=True)
    return net.requires_grad_(False).eval()


def crop_experiment(args, prepared, item, folder, seen):
    splits, model, device, metrics, lut, _ = prepared
    meta = item['meta']
    record = next(r for r in splits['train'] if r['name'] == item['name'])
    torch.manual_seed(meta['crop_seed'])
    ref = fit.train_tensor((record, meta['x'], meta['y']), 512, device, seen)
    source = free.source_for(model, ref, meta['crop_seed'])
    exp = s33.CropExperiment(args, model, metrics, lut, ref, source, folder, item['name'])
    cached = item['stream_evals']['native']
    if any(abs(exp.native_row[k] - cached[k]) > 1e-6 for k in ('actual_bytes', 'lpips', 'dists')):
        raise RuntimeError(f'{exp.name}: 无法重现缓存对应的原版码流指标')
    return exp


def policy_grid(stats):
    grid = {}
    for k, eta in ((8, 1.), (16, 1.), (16, .5), (32, .5), (0, .25), (0, .5), (0, 1.)):
        label = f'topk{k}' if k else 'all'
        grid[f'ora_{label}_eta{int(eta*100):03d}'] = dict(mode='argmax_gated', top_k=k, eta=eta, tau=1e-3)
    grid['ora_soft_eta050'] = dict(mode='soft_gated', top_k=0, eta=.5,
                                   tau=max(stats['v_minus_stats']['std'], 1e-4))
    return grid


def matched_shuffle(base_grid, du, seed, draws=128):
    # 只按上采样后整图标准差选置换，完全不看原图、标签或编码质量。保留完整动作多重集。
    gen = torch.Generator().manual_seed(seed)
    perms = torch.rand((draws, du.numel()), generator=gen).argsort(dim=1).to(du.device)
    candidates = du.flatten()[perms].reshape(-1, 1, 8, 8)
    target = s32.expand8(compose_residual_grid8(base_grid, du)).std(unbiased=False)
    maps = s32.expand8(compose_residual_grid8(base_grid, candidates))
    errors = (maps.std(dim=(-2, -1), unbiased=False).flatten() - target).abs()
    different = (candidates != du).flatten(1).any(1)
    if bool(different.any()):
        errors[~different] = torch.inf
    idx = int(errors.argmin())
    result = candidates[idx:idx+1]
    torch.testing.assert_close(result.flatten().sort().values, du.flatten().sort().values, atol=0, rtol=0)
    return result, {'seed': seed, 'std_abs_error': float(errors[idx]), 'changed': bool(different[idx]),
                    'permutation': perms[idx].tolist()}


@torch.no_grad()
def assert_same_stream(exp, label_a, label_b, trace_a, trace_b, head_a, head_b, overhead):
    # 比较独立解码结果和完整落盘文件。
    rate.verify_trace(trace_a, trace_b)
    data = (exp.out / f'{label_a}.bin').read_bytes()
    if data != (exp.out / f'{label_b}.bin').read_bytes():
        raise RuntimeError(f'{exp.name} {label_a}/{label_b}: 文件内容不同')
    scale, body = s31.unpack_compact(data, overhead)
    def decode(net):
        if isinstance(net, ComposedDeployHead):
            alloc = CausalPriorAllocation(exp.codec, exp.lut, net, scale)
        else:
            alloc = free.Allocation(exp.codec, exp.lut, 'hz', net, scale)
        with alloc.attach():
            rgb = exp.model.decode(stream=body)
        rate.verify_trace(trace_a, alloc.prior.trace)
        return rgb
    if not torch.equal(decode(head_a), decode(head_b)):
        raise RuntimeError(f'{exp.name}: 解码 RGB 不一致')


def check_gate(rows, policies):
    means = {k: s33.average_metric_rows([r[k] for r in rows]) for k in rows[0]
             if isinstance(rows[0][k], dict) and 'rd_stream_total' in rows[0][k]}
    checks, pairs = {}, {}
    for name in policies:
        for ov in (0, 2):
            left = f'{name}_{ov}'
            for right in (f'base_upd0_{ov}', f'{name}_random_{ov}'):
                pairs[f'{left}__{right}'] = s34.paired_with_rd_total(rows, left, right, None)
        checks[name] = {
            'beats_base_0B': means[f'{name}_0']['rd_stream_total'] < means['base_upd0_0']['rd_stream_total'],
            'beats_base_2B': means[f'{name}_2']['rd_stream_total'] < means['base_upd0_2']['rd_stream_total'],
            'beats_random_2B': means[f'{name}_2']['rd_stream_total'] < means[f'{name}_random_2']['rd_stream_total'],
        }
    eligible = [name for name, passed in checks.items() if all(passed.values())]
    best = min(eligible, key=lambda k: means[f'{k}_2']['rd_stream_total'], default=None)
    return dict(means=means, checks=checks, eligible=eligible, best=best, paired=pairs,
                images=[r['image'] for r in rows], rows=rows)


@torch.no_grad()
def oracle_split(args, prepared, items, policies, folder, base_net):
    device = prepared[2]
    zero_net = ActionOrMapHead(base_net.head.semantic[0].num_channels, **METHOD_SPECS['M3']).to(device)
    zero_head = ComposedDeployHead(base_net, zero_net).to(device).eval()
    rows, seen = [], set()
    for i, it in enumerate(items):
        dest = folder / Path(it['name']).stem
        exp = crop_experiment(args, prepared, it, dest, seen)
        base_grid = it['base_grid'].to(device)
        torch.testing.assert_close(compose_residual_grid8(base_grid, torch.zeros_like(base_grid)),
                                   base_grid, rtol=0, atol=0)
        h, z = it['h'].to(device), it['z'].to(device)
        torch.testing.assert_close(s32b.head_grid8(base_net, h, z), base_grid, rtol=0, atol=1e-6)
        row = {'image': it['name'], 'native': {**exp.native_row, **s32.stream_rd(args, exp.native_row)},
               'actions': {}}
        for ov in (0, 2):
            label = f'base_upd0_{ov}'
            row[label], trace = s33.measure_compact_with_trace(args, exp, label, 'hz', base_net, ov)
            zero_label = f'zero_{ov}'
            _, ztrace = measure_causal_compact(args, exp, zero_label, zero_head, ov)
            assert_same_stream(exp, label, zero_label, trace, ztrace, base_net, zero_head, ov)
            row[f'zero_exact_{ov}'] = True
            teacher = f'teacher_fd64_ls_{ov}'
            row[teacher], _ = s33.measure_compact_with_trace(
                args, exp, teacher, 'oracle', s32.expand8(it['u_teacher_ls'].to(device)), ov)
        if args.smoke and i == 0 and folder.name == 'selection':
            verify_smoke_reload(args, prepared, exp, it, base_net, policies['ora_topk16_eta050'])
        for name, cfg in policies.items():
            du = action_values_to_delta_u(it['v_minus'].to(device), it['v_plus'].to(device), eps=args.fd_eps, **cfg)
            action = {'minus': int((du < 0).sum()), 'plus': int((du > 0).sum()),
                      'delta_u': du.flatten().tolist(), 'controls': []}
            def measure(change, label):
                if not bool(change.any()):
                    return [dict(row[f'base_upd0_{ov}']) for ov in (0, 2)]
                grid = s32.expand8(compose_residual_grid8(base_grid, change))
                return [s33.measure_compact_with_trace(args, exp, f'{label}_{ov}', 'oracle', grid, ov)[0]
                        for ov in (0, 2)]
            row[f'{name}_0'], row[f'{name}_2'] = measure(du, name)
            for j in range(args.oracle_random_seeds):
                seed = 351000 + 100 * it['meta']['idx'] + j
                rand, info = matched_shuffle(base_grid, du, seed)
                info['ov0'], info['ov2'] = measure(rand, f'{name}_random{j}')
                action['controls'].append(info)
            for ov in (0, 2):
                row[f'{name}_random_{ov}'] = s33.average_metric_rows([x[f'ov{ov}'] for x in action['controls']])
            row['actions'][name] = action
        s31.save_atomic(exp.out / 'result.json', row)
        rows.append(row)
        print(f'[35A {folder.name} {i+1}/{len(items)}] {it["name"]} zero_exact=0B+2B', flush=True)
        del exp
    return check_gate(rows, policies)


def run_phase_35a_oracle(args, prepared, train_items):
    out = args.output / 'phase35a_oracle'
    out.mkdir(parents=True, exist_ok=True)
    if args.oracle_train_n + args.oracle_confirm_n > len(train_items):
        raise ValueError('筛选图与确认图必须互斥')
    selection = train_items[:args.oracle_train_n]
    confirm = train_items[args.oracle_train_n:args.oracle_train_n + args.oracle_confirm_n]
    stats = summarize_action_dataset(selection, args.rate_weight)
    policies = policy_grid(stats)
    base_net = load_base(args, prepared)
    result = oracle_split(args, prepared, selection, policies, out / 'selection', base_net)
    name = result['best']
    s31.save_atomic(out / 'selection.json', {'policies': policies, 'selection': result})
    hold = None
    if name is not None:
        hold = oracle_split(args, prepared, confirm, {name: policies[name]}, out / 'confirmation', base_net)
    passed = bool(hold and hold['eligible'] and not args.smoke)
    summary = dict(smoke=args.smoke, selection=result, confirmation=hold, policy_grid=policies,
                   selection_action_stats=stats, selected_policy_name=name, selected_policy_cfg=policies.get(name),
                   oracle_gate_passed=passed, confirm_plan=[it['name'] for it in confirm],
                   control_seeds=args.oracle_random_seeds, shuffle_draws=128, fd_eps=args.fd_eps,
                   gate_rule='两个互斥子集均需 0B/2B 完整 RD 均值优于底座，2B 优于匹配随机均值。确认阶段不重选。')
    s31.save_atomic(out / 'summary.json', summary)
    print(f'[35A GATE] passed={passed} selected={name} smoke={args.smoke}', flush=True)
    return summary


# ------------------------- 5. 折内训练与验证 -------------------------

def compute_fold_stats(fold_items):
    p6 = torch.cat([it['prob6'] for it in fold_items], dim=0)
    prob_mean = p6.mean(dim=(0, 2, 3), keepdim=True)
    prob_std = p6.std(dim=(0, 2, 3), unbiased=False, keepdim=True).clamp(min=1e-6)
    dc = torch.cat([it['delta_comp'] for it in fold_items], dim=0)
    s_lp = float(dc[:, 0].std(unbiased=False).clamp(min=1e-6))
    s_di = float(dc[:, 1].std(unbiased=False).clamp(min=1e-6))
    s_rt = float(dc[:, 2].std(unbiased=False).clamp(min=1e-6))
    v_all = torch.cat([torch.cat((it['v_minus'], it['v_plus']), dim=1) for it in fold_items], dim=0)
    s_v = float(v_all.std(unbiased=False).clamp(min=1e-6))
    return {'prob_mean': prob_mean, 'prob_std': prob_std, 's_lp': s_lp, 's_di': s_di, 's_rt': s_rt, 's_v': s_v}


def action_value_loss(net, h_b, z_b, p_b, dc_target, vm_target, vp_target, s_v, *, value_weight=1.0, huber_delta=1.0):
    vm_pred, vp_pred, _phys_c, norm_c = net.forward_physical_action_values(h_b, z_b, p_b)
    scales = net.comp_scales.view(1, 3, 1, 1, 1)
    norm_t = dc_target / scales
    loss_lp = F.huber_loss(norm_c[:, 0], norm_t[:, 0], delta=huber_delta)
    loss_di = F.huber_loss(norm_c[:, 1], norm_t[:, 1], delta=huber_delta)
    loss_rt = F.huber_loss(norm_c[:, 2], norm_t[:, 2], delta=huber_delta)
    v_pred = torch.cat((vm_pred, vp_pred), dim=1) / float(s_v)
    v_true = torch.cat((vm_target, vp_target), dim=1) / float(s_v)
    loss_v = F.huber_loss(v_pred, v_true, delta=huber_delta)
    return (loss_lp + loss_di + loss_rt) / 3.0 + float(value_weight) * loss_v


def _average_ranks_np(arr):
    """处理并列值的标准平均排名（mid-rank），消除 argsort(argsort) 的任意破平偏差。"""
    arr = np.asarray(arr, dtype=np.float64).ravel()
    n = arr.size
    order = np.argsort(arr, kind='mergesort')
    sorted_a = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def rank_corr_spearman(a, b):
    va = a.detach().float().cpu().numpy().ravel()
    vb = b.detach().float().cpu().numpy().ravel()
    if va.size < 2 or float(np.std(va)) < 1e-12 or float(np.std(vb)) < 1e-12:
        return 0.0
    ra = _average_ranks_np(va)
    rb = _average_ranks_np(vb)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(np.dot(ra, rb) / denom) if denom > 0 else 0.0


@torch.no_grad()
def evaluate_oof_predictions(net, val_items, device, policy_cfg, s_v):
    net.eval()
    h_b = torch.cat([it['h'] for it in val_items], dim=0).to(device)
    z_b = torch.cat([it['z'] for it in val_items], dim=0).to(device)
    p_b = torch.cat([it['prob6'] for it in val_items], dim=0).to(device)

    if net.objective == 'map_mse':
        du_pred = net.forward_delta_grid8(h_b, z_b, p_b)
        du_true = torch.cat([it['delta_u_target'] for it in val_items], dim=0).to(device)
        mse = float(F.mse_loss(du_pred, du_true))
        sst = float(((du_true - du_true.mean()) ** 2).mean())
        r2 = 1.0 - mse / sst if sst > 0 else 0.0
        cos = float(statistics.mean(s32.cosine(du_pred[i:i+1], du_true[i:i+1]) for i in range(len(val_items))))
        return {'val_loss': mse, 'map_r2': r2, 'map_cos': cos, 'map_mse': mse}

    dc_t = torch.cat([it['delta_comp'] for it in val_items], dim=0).to(device)
    vm_t = torch.cat([it['v_minus'] for it in val_items], dim=0).to(device)
    vp_t = torch.cat([it['v_plus'] for it in val_items], dim=0).to(device)
    v_loss = float(action_value_loss(net, h_b, z_b, p_b, dc_t, vm_t, vp_t, s_v))
    vm_p, vp_p, _, _ = net.forward_physical_action_values(h_b, z_b, p_b)

    v_pred_all = torch.cat((vm_p, vp_p), dim=1).flatten()
    v_true_all = torch.cat((vm_t, vp_t), dim=1).flatten()
    sse = float(((v_pred_all - v_true_all) ** 2).sum())
    sst = float(((v_true_all - v_true_all.mean()) ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    va = v_pred_all - v_pred_all.mean()
    vb = v_true_all - v_true_all.mean()
    pearson = float(torch.dot(va, vb) / (va.norm() * vb.norm() + 1e-12))
    spearman = rank_corr_spearman(v_pred_all, v_true_all)

    diff_t = (vp_t - vm_t).flatten()
    diff_p = (vp_p - vm_p).flatten()
    nz = diff_t.abs() > 1e-9
    rank_acc = float(((diff_p[nz] * diff_t[nz]) > 0).float().mean()) if bool(nz.any()) else 0.0

    du_p = action_values_to_delta_u(
        vm_p, vp_p, eps=net.eps, eta=policy_cfg['eta'], top_k=policy_cfg['top_k'],
        mode=policy_cfg['mode'], tau=policy_cfg['tau'],
    )
    act_minus = (du_p < 0).flatten()
    act_plus = (du_p > 0).flatten()
    act_any = act_minus | act_plus
    # 明确口径：这是单格代理标签收益（fixed_s0 估计码率），不等价于真实联合码流 RD 收益
    true_label_v = torch.where(act_plus, vp_t.flatten(), torch.where(act_minus, vm_t.flatten(), torch.zeros_like(vm_t.flatten())))
    n_taken = int(act_any.sum())
    pos_hit_rate = float((true_label_v[act_any] > 0).float().mean()) if n_taken > 0 else 0.0
    mean_label_v_active = float(true_label_v[act_any].mean()) if n_taken > 0 else 0.0
    mean_label_v_all = float(true_label_v.mean())
    oracle_label_v = float(torch.clamp(torch.maximum(vm_t, vp_t), min=0.0).mean())

    return {
        'val_loss': v_loss,
        'value_r2': r2,
        'value_pearson': pearson,
        'value_spearman': spearman,
        'action_rank_acc': rank_acc,
        'active_action_frac': float(act_any.float().mean()),
        'positive_value_hit_rate': pos_hit_rate,
        'mean_single_cell_label_v_active': mean_label_v_active,
        'mean_single_cell_label_v_all': mean_label_v_all,
        'oracle_single_cell_label_v_all': oracle_label_v,
        'single_cell_label_capture_ratio': float(mean_label_v_all / oracle_label_v) if oracle_label_v > 1e-12 else 0.0,
    }


def train_one_head(method_name, semantic_channels, train_items, val_items, device, *,
                   policy_cfg, steps_list, schedule_steps=200, lr=2e-3, weight_decay=1e-2, seed=35000,
                   eps=0.03, lpips_weight=1.0, dists_weight=1.0, rate_weight=1.8, capture_states=False):
    """统一使用 schedule_steps 控制余弦学习率轨迹，仅在 max(steps_list) 停止，消除 CV 与终训轨迹偏差。"""
    spec = METHOD_SPECS[method_name]
    fstats = compute_fold_stats(train_items)
    torch.manual_seed(seed)
    net = ActionOrMapHead(
        semantic_channels, use_prob=spec['use_prob'], objective=spec['objective'],
        width=32, alpha=8.0, clamp_val=0.5, eps=eps,
        lpips_weight=lpips_weight, dists_weight=dists_weight, rate_weight=rate_weight,
    ).to(device)
    net.set_prob_norm(fstats['prob_mean'], fstats['prob_std'])
    net.set_comp_scales(fstats['s_lp'], fstats['s_di'], fstats['s_rt'])
    net.set_policy(policy_cfg['mode'], policy_cfg['eta'], policy_cfg['top_k'], policy_cfg['tau'])

    max_step = max(steps_list)
    t_max = max(int(schedule_steps), int(max_step), 1)
    eval_set = set(steps_list)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=lr * 0.05)

    h_b = torch.cat([it['h'] for it in train_items], dim=0).to(device)
    z_b = torch.cat([it['z'] for it in train_items], dim=0).to(device)
    p_b = torch.cat([it['prob6'] for it in train_items], dim=0).to(device)
    du_t = torch.cat([it['delta_u_target'] for it in train_items], dim=0).to(device)
    dc_t = torch.cat([it['delta_comp'] for it in train_items], dim=0).to(device)
    vm_t = torch.cat([it['v_minus'] for it in train_items], dim=0).to(device)
    vp_t = torch.cat([it['v_plus'] for it in train_items], dim=0).to(device)

    history = {}
    saved_states = {}
    net.train()
    for st in range(1, max_step + 1):
        optimizer.zero_grad(set_to_none=True)
        if spec['objective'] == 'map_mse':
            loss = F.mse_loss(net.forward_delta_grid8(h_b, z_b, p_b), du_t)
        else:
            loss = action_value_loss(net, h_b, z_b, p_b, dc_t, vm_t, vp_t, fstats['s_v'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if st in eval_set:
            if val_items:
                history[st] = {'train_loss': float(loss.detach()), 'lr': float(optimizer.param_groups[0]['lr']),
                               **evaluate_oof_predictions(net, val_items, device, policy_cfg, fstats['s_v'])}
                net.train()
            if capture_states:
                saved_states[st] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.eval()
    return net, history, fstats, saved_states


def save_deployment(path, head):
    from safetensors.torch import save_file
    delta = head.delta_net
    save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, path)
    cfg = {
        'sha256': base.sha256(path), 'semantic_channels': delta.semantic[0].num_channels,
        'base': dict(grid=8, alpha=head.base_net.alpha, clamp_val=head.base_net.clamp_val),
        'delta': dict(use_prob=delta.use_prob, objective=delta.objective, width=delta.width,
                      alpha=delta.alpha, clamp_val=delta.clamp_val, eps=delta.eps),
        'policy': delta.get_policy_cfg(),
        'scale_min': head.scale_min, 'scale_max': head.scale_max,
        'base_parameters': sum(p.numel() for p in head.base_net.parameters()),
        'delta_parameters': sum(p.numel() for p in delta.parameters()),
        'deployment_parameters': sum(p.numel() for p in head.parameters()),
    }
    s31.save_atomic(path.with_suffix('.json'), cfg)
    return cfg


def reload_deployment(path, device):
    from safetensors.torch import load_file
    cfg = json.loads(path.with_suffix('.json').read_text())
    if base.sha256(path) != cfg['sha256']:
        raise ValueError(f'部署权重 SHA-256 不符: {path}')
    base_net = s31.GainHead(cfg['semantic_channels'], **cfg['base'])
    delta = ActionOrMapHead(cfg['semantic_channels'], **cfg['delta'])
    net = ComposedDeployHead(base_net, delta, cfg['scale_min'], cfg['scale_max'])
    net.load_state_dict(load_file(path), strict=True)
    if delta.get_policy_cfg() != cfg['policy']:
        raise RuntimeError('部署策略与权重不符')
    return net.to(device).eval()


@torch.no_grad()
def verify_smoke_reload(args, prepared, exp, item, base_net, policy):
    # 在训练图上用非零探针验证 μ/σ 因果部署、策略重载和真实比特流，不训练任何学生。
    device = prepared[2]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []):
        torch.manual_seed(35001)
        delta = ActionOrMapHead(item['z'].shape[1], **METHOD_SPECS['M3'], eps=args.fd_eps).to(device)
        delta.fusion[-1].weight.normal_(0, .01)
    delta.set_policy(**policy)
    head = ComposedDeployHead(base_net, delta).eval()
    file = exp.out / 'probe.safetensors'
    cfg = save_deployment(file, head)
    restored = reload_deployment(file, device)
    prior = s32b.extract_stage33_priors(prepared[1], prepared[4], exp.ref, exp.source, verify_causal=True)
    summary = extract_prob_summary_6ch(prior['mu0'], prior['sigma0'])
    torch.testing.assert_close(summary, item['prob6'].to(device), atol=1e-5, rtol=1e-5)
    grid = head(prior['h'], prior['z'], mu0=prior['mu0'], sigma0=prior['sigma0'])
    if torch.equal(grid, base_net(prior['h'], prior['z'], 'hz')):
        raise RuntimeError('非零部署探针未产生动作')
    for ov in (0, 2):
        a, b = f'probe_{ov}', f'reload_{ov}'
        row, trace = measure_causal_compact(args, exp, a, head, ov)
        _, replay = measure_causal_compact(args, exp, b, restored, ov)
        assert_same_stream(exp, a, b, trace, replay, head, restored, ov)
        ref, rt = s33.measure_compact_with_trace(args, exp, f'probe_oracle_{ov}', 'oracle', grid, ov)
        s33.assert_oracle_hz_equivalence(ref, rt, row, trace, '35A-smoke')
    print('[35A RELOAD PASSED] 0B+2B', cfg['deployment_parameters'], flush=True)


def run_phase_35b_cv(args, prepared, train_items, policy_cfg):
    """Phase 35B：4 折按原图名分组 CV 筛候选步数 + 内部留出训练图真实 2B 完整码流 RD 锁步数（零开发集泄漏）。"""
    from safetensors.torch import load_file

    splits, model, device, metrics, lut, _ = prepared
    semantic_channels = model.codec_model.hyper_dec.feat_in[0].out_channels
    scale_min = float(getattr(model.codec_model.gaussian_encoder, 'scale_min', 0.11))
    scale_max = float(getattr(model.codec_model.gaussian_encoder, 'scale_max', 64.0))

    base_net = s31.GainHead(semantic_channels, grid=8, alpha=8.0).to(device)
    base_net.load_state_dict(load_file(args.ckpt_antithetic), strict=True)
    base_net.eval()

    out_dir = args.output / 'phase35b_cv'
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_list = s34.parse_int_list(args.cv_steps)
    schedule_steps = max(args.schedule_steps, max(steps_list))

    folds = build_image_grouped_folds(train_items, n_folds=4)
    cv_summary = {}
    shortlists = {}
    fold0_states = {}

    for m in METHODS:
        per_step_buckets = {st: [] for st in steps_list}
        for f_idx, val_idx in enumerate(folds):
            val_set = set(val_idx)
            tr_sub = [train_items[i] for i in range(len(train_items)) if i not in val_set]
            va_sub = [train_items[i] for i in val_idx]
            _net, hist, _, states = train_one_head(
                m, semantic_channels, tr_sub, va_sub, device,
                policy_cfg=policy_cfg, steps_list=steps_list, schedule_steps=schedule_steps,
                lr=args.lr, weight_decay=args.weight_decay, seed=35200 + f_idx,
                eps=args.fd_eps, lpips_weight=args.lpips_weight,
                dists_weight=args.dists_weight, rate_weight=args.rate_weight,
                capture_states=(f_idx == 0),
            )
            if f_idx == 0:
                fold0_states[m] = states
            for st in steps_list:
                per_step_buckets[st].append(hist[st])

        agg_by_step = {str(st): s33.average_dict_rows(per_step_buckets[st]) for st in steps_list}
        ranked_steps = sorted(steps_list, key=lambda st: agg_by_step[str(st)]['val_loss'])
        shortlists[m] = ranked_steps[:max(1, min(args.cv_top_candidates, len(ranked_steps)))]
        cv_summary[m] = {'sup_ranked_candidates': shortlists[m], 'by_step': agg_by_step}
        bm = agg_by_step[str(shortlists[m][0])]
        if METHOD_SPECS[m]['objective'] == 'action_value':
            print(f"[35B-OOF {m}] top_cands={shortlists[m]} best_sup_loss={bm['val_loss']:.4f} | "
                  f"R2={bm['value_r2']:+.4f} pearson={bm['value_pearson']:+.4f} spearman={bm['value_spearman']:+.4f} "
                  f"rankAcc={bm['action_rank_acc']:.3f} posHit={bm['positive_value_hit_rate']:.3f}", flush=True)
        else:
            print(f"[35B-OOF {m}] top_cands={shortlists[m]} best_sup_loss={bm['val_loss']:.2e} | "
                  f"map_R2={bm['map_r2']:+.4f} map_cos={bm['map_cos']:+.4f}", flush=True)

    # 第二步：在 Fold 0 留出训练图（严格属于 64 张训练教师，绝不碰开发集）上用真实 2B 完整码流 RD 锁定最终早停步数
    train_by_name = {r['name']: r for r in splits['train']}
    holdout_items = [train_items[i] for i in folds[0]][:args.cv_rd_holdout_n]
    rd_work = out_dir / '_holdout_rd'
    rd_work.mkdir(parents=True, exist_ok=True)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = rd_work

    holdout_rd_rows = {m: {st: [] for st in shortlists[m]} for m in METHODS}
    base_holdout_rds = []
    seen = set()

    for idx, it in enumerate(holdout_items):
        meta = it['meta']
        crop_item = (train_by_name[meta['name']], meta['x'], meta['y'])
        crop_seed = int(meta['crop_seed'])
        torch.manual_seed(crop_seed)
        ref = fit.train_tensor(crop_item, 512, device, seen)
        source = free.source_for(model, ref, crop_seed)
        exp = s33.CropExperiment(
            sub_args, model, metrics, lut, ref, source,
            rd_work / f'ho_{idx:02d}_{Path(meta["name"]).stem}', meta['name'],
        )
        r_base, _ = s33.measure_compact_with_trace(args, exp, 'base_upd0_2', 'hz', base_net, 2)
        base_holdout_rds.append(r_base['rd_stream_total'])

        for m in METHODS:
            spec = METHOD_SPECS[m]
            for st in shortlists[m]:
                dn = ActionOrMapHead(
                    semantic_channels, use_prob=spec['use_prob'], objective=spec['objective'],
                    width=32, eps=args.fd_eps, lpips_weight=args.lpips_weight,
                    dists_weight=args.dists_weight, rate_weight=args.rate_weight,
                ).to(device)
                dn.load_state_dict(fold0_states[m][st], strict=True)
                dhead = ComposedDeployHead(base_net, dn, scale_min=scale_min, scale_max=scale_max).to(device).eval()
                r2, _ = measure_causal_compact(args, exp, f'{m}_st{st}_2', dhead, 2)
                holdout_rd_rows[m][st].append({'image': it['name'], **r2})
        del ref, source, exp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    locked_steps = {}
    base_ho_mean = float(statistics.mean(base_holdout_rds))
    for m in METHODS:
        cand_rd_means = {
            str(st): s33.average_metric_rows(holdout_rd_rows[m][st])
            for st in shortlists[m]
        }
        best_st = min(shortlists[m], key=lambda st: cand_rd_means[str(st)]['rd_stream_total'])
        locked_steps[m] = int(best_st)
        cv_summary[m]['holdout_2B_rd_selection'] = {
            'n_holdout_train_images': len(holdout_items),
            'base_upd0_rd_total': base_ho_mean,
            'candidates': cand_rd_means, 'rows': holdout_rd_rows[m],
            'locked_step': int(best_st),
        }
        print(f"[35B-RDSelect {m}] base_RD={base_ho_mean:.5f} | "
              + ' '.join(f"st{st}={cand_rd_means[str(st)]['rd_stream_total']:.5f}" for st in shortlists[m])
              + f" => LOCKED step={best_st}", flush=True)

    result = {
        'n_train': len(train_items),
        'n_folds': len(folds),
        'grouped_by_source_image': True,
        'schedule_steps': schedule_steps,
        'policy_cfg': policy_cfg,
        'locked_steps': locked_steps,
        'cv': cv_summary,
    }
    s31.save_atomic(out_dir / 'summary.json', result)
    return result


# ------------------------- 6. Phase 35C：2×2 完整对照 × 3 种子真实码流评估 -------------------------

def run_phase_35c_eval(args, prepared, train_items, dev_diag_items, policy_cfg, locked_steps, schedule_steps):
    """Phase 35C：按统一 schedule_steps 与内部 RD 锁定步数训练 M0/M1/M2/M3 × 3 种子，完整验收零动作/重载/编解码一致。"""
    from safetensors.torch import load_file

    splits, model, device, metrics, lut, _ = prepared
    semantic_channels = model.codec_model.hyper_dec.feat_in[0].out_channels
    scale_min = float(getattr(model.codec_model.gaussian_encoder, 'scale_min', 0.11))
    scale_max = float(getattr(model.codec_model.gaussian_encoder, 'scale_max', 64.0))

    base_net = s31.GainHead(semantic_channels, grid=8, alpha=8.0).to(device)
    base_net.load_state_dict(load_file(args.ckpt_antithetic), strict=True)
    base_net.eval()
    base_params = int(sum(p.numel() for p in base_net.parameters()))

    out_dir = args.output / 'phase35c_eval'
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    seeds = s34.parse_int_list(args.seeds)
    deploy_models, originals = {}, {}
    model_meta = {}
    for m in METHODS:
        st_lock = int(locked_steps[m])
        for s_idx, sd in enumerate(seeds):
            tag = f'{m}_s{s_idx}'
            delta_net, _, _, _ = train_one_head(
                m, semantic_channels, train_items, [], device,
                policy_cfg=policy_cfg, steps_list=[st_lock], schedule_steps=schedule_steps,
                lr=args.lr, weight_decay=args.weight_decay, seed=sd,
                eps=args.fd_eps, lpips_weight=args.lpips_weight,
                dists_weight=args.dists_weight, rate_weight=args.rate_weight,
            )
            ckpt_p = ckpt_dir / f'{tag}.safetensors'
            originals[tag] = ComposedDeployHead(base_net, delta_net, scale_min, scale_max).eval()
            cfg = save_deployment(ckpt_p, originals[tag])
            deploy_models[tag] = reload_deployment(ckpt_p, device)
            d_params = cfg['delta_parameters']
            model_meta[tag] = {**cfg, 'method': m, 'seed': int(sd), 'steps': st_lock,
                               'schedule_steps': int(schedule_steps), 'policy_cfg': policy_cfg,
                               'checkpoint': str(ckpt_p)}
            print(f'[35C-Trained {tag}] base={base_params} + delta={d_params} = total={base_params+d_params} steps={st_lock}/{schedule_steps}', flush=True)

    selected_records = [r for r in splits['calibration'] if r['name'] in free.HEAD_IMAGES]
    if args.dev_limit > 0:
        selected_records = selected_records[:args.dev_limit]
    expected_n = args.dev_limit if args.dev_limit > 0 else len(free.HEAD_IMAGES)
    if len(selected_records) != expected_n:
        raise RuntimeError(f'开发验证图数量不符：期望 {expected_n}，实际 {len(selected_records)}')

    dev_diag_by_name = {it['name']: it for it in dev_diag_items}
    rows = []
    dev_teacher_gaps = {'antithetic_upd0': [], **{t: [] for t in deploy_models}}

    for i, record in enumerate(selected_records):
        exp_dir = out_dir / Path(record['name']).stem
        if exp_dir.exists():
            shutil.rmtree(exp_dir)
        exp = free.ImageExperiment(sub_args, model, device, metrics, lut, record)
        nat = {**exp.native_row, **s32.stream_rd(args, exp.native_row)}
        u0, _ = s33.measure_compact_with_trace(args, exp, 'uniform_0', 'uniform', None, 0)
        u2, _ = s33.measure_compact_with_trace(args, exp, 'uniform_2', 'uniform', None, 2)
        b0, tr_b0 = s33.measure_compact_with_trace(args, exp, 'antithetic_upd0_0', 'hz', base_net, 0)
        b2, tr_b2 = s33.measure_compact_with_trace(args, exp, 'antithetic_upd0_2', 'hz', base_net, 2)
        row = {
            'image': exp.name, 'native': nat, 'uniform_0': u0, 'uniform_2': u2,
            'antithetic_upd0_0': b0, 'antithetic_upd0_2': b2,
        }

        # 首图强断言：零初始化的 Stage 35 部署头（Δu=0）必须比特级精确复现 Antithetic 码流！
        pri0 = None
        if i == 0:
            pri0 = s32b.extract_stage33_priors(model, lut, exp.ref, exp.source, verify_causal=True)
            zero_dn = ActionOrMapHead(semantic_channels, use_prob=True, objective='action_value', width=32, eps=args.fd_eps).to(device).eval()
            zero_deploy = ComposedDeployHead(base_net, zero_dn, scale_min=scale_min, scale_max=scale_max).to(device).eval()
            z2, tr_z2 = measure_causal_compact(args, exp, 'zero_delta_chk_2', zero_deploy, 2)
            s33.assert_oracle_hz_equivalence(b2, tr_b2, z2, tr_z2, '35C:zero_delta_equals_antithetic')
            print('[35C-Check] Δu=0 == Antithetic exact bitstream PASSED!', flush=True)

        diag_item = dev_diag_by_name.get(exp.name)
        diag_t_row = diag_t_tr = None
        if diag_item is not None:
            d_nat = diag_item['stream_evals']['native']
            if (int(d_nat['actual_bytes']) != int(nat['actual_bytes'])
                    or abs(float(d_nat['lpips']) - float(nat['lpips'])) > 1e-6
                    or abs(float(d_nat['dists']) - float(nat['dists'])) > 1e-6):
                raise RuntimeError(f'{exp.name}: 开发测距教师与正式评估 Native 不一致！')
            diag_t_row, diag_t_tr = s33.measure_compact_with_trace(
                args, exp, 'dev_diag_teacher_2', 'oracle', s32.expand8(diag_item['u_teacher_ls'].to(device)), 2)
            fl_b = s33.symbol_flip_diagnostics(exp.native_trace['symbols'], diag_t_tr['symbols'], tr_b2['symbols'])
            base_rd = float(b2['rd_stream_total'])
            teach_rd = float(diag_t_row['rd_stream_total'])
            fl_b.update({'image': exp.name, 'student_rd_total': base_rd, 'teacher_rd_total': teach_rd,
                         'base_rd_total': base_rd, 'rd_gap_vs_teacher_total': float(base_rd - teach_rd),
                         'recovery_over_base': 0.0 if (base_rd - teach_rd) > 1e-9 else None})
            dev_teacher_gaps['antithetic_upd0'].append(fl_b)

        for tag, dhead in deploy_models.items():
            r0, tr0 = measure_causal_compact(args, exp, f'{tag}_0', dhead, 0)
            r2, tr2 = measure_causal_compact(args, exp, f'{tag}_2', dhead, 2)
            if i == 0:
                for ov, trace in ((0, tr0), (2, tr2)):
                    lbl = f'{tag}_original_{ov}'
                    _, orig = measure_causal_compact(args, exp, lbl, originals[tag], ov)
                    assert_same_stream(exp, lbl, f'{tag}_{ov}', orig, trace, originals[tag], dhead, ov)
                model_meta[tag]['reload_exact_0B_2B'] = True
                u32_chk = dhead(pri0['h'], pri0['z'], mu0=pri0['mu0'], sigma0=pri0['sigma0'])
                r_ora, tr_ora = s33.measure_compact_with_trace(args, exp, f'{tag}_ora_chk_2', 'oracle', u32_chk, 2)
                s33.assert_oracle_hz_equivalence(r_ora, tr_ora, r2, tr2, f'35C:{tag}')
            row[f'{tag}_0'] = r0
            row[f'{tag}_2'] = r2

            if diag_item is not None and diag_t_row is not None:
                fl = s33.symbol_flip_diagnostics(exp.native_trace['symbols'], diag_t_tr['symbols'], tr2['symbols'])
                base_rd = float(b2['rd_stream_total'])
                teach_rd = float(diag_t_row['rd_stream_total'])
                stu_rd = float(r2['rd_stream_total'])
                denom = base_rd - teach_rd
                fl.update({
                    'image': exp.name, 'student_rd_total': stu_rd, 'teacher_rd_total': teach_rd,
                    'base_rd_total': base_rd, 'rd_gap_vs_teacher_total': float(stu_rd - teach_rd),
                    'recovery_over_base': float((base_rd - stu_rd) / denom) if denom > 1e-9 else None,
                })
                dev_teacher_gaps[tag].append(fl)

        s31.save_atomic(exp.out / 'result.json', row)
        rows.append(row)
        print(f'[35C {i+1:2d}/{len(selected_records)}] {exp.name} upd0={b2["rd_stream_total"]:.5f} '
              + ' '.join(f'{m}_s0={row[f"{m}_s0_2"]["rd_stream_total"]:.5f}' for m in METHODS), flush=True)

    labels = ['native', 'uniform_0', 'uniform_2', 'antithetic_upd0_0', 'antithetic_upd0_2']
    for tag in deploy_models:
        labels.extend([f'{tag}_0', f'{tag}_2'])

    means = {lbl: s33.average_metric_rows([r[lbl] for r in rows]) for lbl in labels}
    byte_stats = {lbl: s33.byte_error_summary(rows, lbl, args.byte_tolerance) for lbl in labels if lbl != 'native'}

    method_tags_map = {m: [f'{m}_s{s_idx}' for s_idx in range(len(seeds))] for m in METHODS}
    method_3seed_summary = {m: s34._aggregate_seed_group(means, byte_stats, tags) for m, tags in method_tags_map.items()}
    avg_rows = s34.build_seed_averaged_rows(rows, method_tags_map)

    key_pairs = [
        ('M1_3seed_avg_2', 'M0_3seed_avg_2'),
        ('M3_3seed_avg_2', 'M2_3seed_avg_2'),
        ('M3_3seed_avg_2', 'M1_3seed_avg_2'),
        ('M2_3seed_avg_2', 'M0_3seed_avg_2'),
        ('M3_3seed_avg_2', 'M0_3seed_avg_2'),
        ('M1_3seed_avg_0', 'M0_3seed_avg_0'),
        ('M3_3seed_avg_0', 'M2_3seed_avg_0'),
    ]
    for m in METHODS:
        for ov in ('0', '2'):
            key_pairs.append((f'{m}_3seed_avg_{ov}', f'antithetic_upd0_{ov}'))
            key_pairs.append((f'{m}_3seed_avg_{ov}', 'native'))
            key_pairs.append((f'{m}_3seed_avg_{ov}', f'uniform_{ov}'))

    paired_2x2 = {}
    for l_k, r_k in key_pairs:
        paired_2x2[f'{l_k}__{r_k}__all'] = s34.paired_with_rd_total(avg_rows, l_k, r_k, None)
        if l_k.endswith('_2'):
            paired_2x2[f'{l_k}__{r_k}__tol'] = s34.paired_with_rd_total(avg_rows, l_k, r_k, args.byte_tolerance)

    dev_gap_summary = {m: s34.aggregate_dev_teacher_gaps(glist) for m, glist in dev_teacher_gaps.items() if glist}

    summary = {
        'n_images': len(rows),
        'policy_cfg': policy_cfg,
        'locked_steps': locked_steps,
        'schedule_steps': int(schedule_steps),
        'model_meta': model_meta,
        'means': means,
        'byte_error_summary': byte_stats,
        'method_3seed_summary': method_3seed_summary,
        'paired_2x2': paired_2x2,
        'dev_diag_teacher_gap': dev_gap_summary,
        'dev_diag_per_image': {m: g for m, g in dev_teacher_gaps.items() if g},
        'images': [r['image'] for r in rows],
        'rows': rows,
    }
    s31.save_atomic(out_dir / 'summary.json', summary)
    print('[35C 2x2 3-SEED SUMMARY]', json.dumps(method_3seed_summary, indent=2), flush=True)
    return summary


# ------------------------- 7. CLI 参数与主流程 -------------------------

def validate_args(parser, args):
    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if not (args.teacher_bank_dir / 'manifest.json').is_file():
        parser.error(f'教师库缺少 manifest.json: {args.teacher_bank_dir}')
    if not args.ckpt_antithetic.is_file():
        parser.error(f'--ckpt-antithetic 不存在: {args.ckpt_antithetic}')
    if args.fd_eps <= 0:
        parser.error('--fd-eps 必须 > 0')
    if args.smoke and args.phase != '35a':
        parser.error('冒烟仅能运行 35A')
    steps = s34.parse_int_list(args.cv_steps)
    if len(set(steps)) != len(steps) or len(steps) < 2 or min(steps) < 1 or max(steps) > args.schedule_steps:
        parser.error('CV 步数必须为调度周期内的不同正整数')
    if args.oracle_train_n < 1 or args.oracle_confirm_n < 1 or not 3 <= args.oracle_random_seeds <= 5:
        parser.error('35A 参数非法')
    if args.schedule_steps < 1 or args.cv_top_candidates not in (2, 3) or args.cv_rd_holdout_n < 1:
        parser.error('35B 参数非法')
    if args.dev_limit < 0:
        parser.error('--dev-limit 必须 >= 0')
    if args.output.exists() and not args.resume:
        parser.error('输出目录已存在（如需续跑请加 --resume）')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest',
                'teacher-bank-dir', 'ckpt-antithetic', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--dev-diag-bank-dir', type=Path, help='仅用于评估测距的开发教师目录（绝不用于选参/训练）')
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--phase', choices=('all', '35a', '35b', '35c'), default='35a')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='仅验收真实码流与权重重载，不用于锁定策略')
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=1.8)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--lpips-weight', type=float, default=1.0)
    parser.add_argument('--dists-weight', type=float, default=1.0)
    parser.add_argument('--rate-weight', type=float)
    parser.add_argument('--fd-eps', type=float, default=0.03)
    parser.add_argument('--teacher-std', type=float, default=0.025)
    parser.add_argument('--teacher-std-candidates', type=str, default='0.005,0.01,0.02,0.025,0.04,0.06')
    parser.add_argument('--oracle-train-n', type=int, default=16, help='Phase 35A 训练集策略选择样本数')
    parser.add_argument('--oracle-confirm-n', type=int, default=8, help='Phase 35A 独立训练确认样本数')
    parser.add_argument('--oracle-random-seeds', type=int, default=3, help='匹配随机动作对照种子数')
    parser.add_argument('--cv-steps', type=str, default='10,20,35,50,80,120,200')
    parser.add_argument('--schedule-steps', type=int, default=200, help='CV 与最终训练统一余弦调度总步数')
    parser.add_argument('--cv-top-candidates', type=int, default=3, help='35B 进入真实 2B RD 复选的候选步数')
    parser.add_argument('--cv-rd-holdout-n', type=int, default=8, help='35B 内部留出训练图真实 2B RD 复选张数')
    parser.add_argument('--seeds', type=str, default='35392,36392,37392')
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--dev-limit', type=int, default=0)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.teacher_start = 'warm'
    validate_args(parser, args)

    fingerprints = s34.compute_fingerprints(args)
    if args.resume:
        s34.check_resume_config_compatibility(args.output / 'config.json', fingerprints)

    cfg_file = args.output / 'config.json'
    if args.resume and cfg_file.is_file():
        previous = json.loads(cfg_file.read_text())
        for k in ('seed', 'oracle_train_n', 'oracle_confirm_n', 'oracle_random_seeds', 'smoke', 'schedule_steps',
                  'cv_steps', 'cv_top_candidates', 'cv_rd_holdout_n', 'lr', 'weight_decay', 'seeds'):
            if previous.get(k) != getattr(args, k):
                raise ValueError(f'配置与已有实验不符: {k}')
    prepared = free.prepare(args)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    s31.save_atomic(args.output / 'config.json', {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'fingerprints': fingerprints,
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
    })

    train_items, _ = load_and_verify_action_dataset(
        args.teacher_bank_dir, args.teacher_bank_dir / 'manifest.json',
        args, fingerprints, prepared[0], expected_role='train_only',
    )
    dev_diag_items = []
    # Phase 35A
    s35a_path = args.output / 'phase35a_oracle' / 'summary.json'
    if args.phase in ('all', '35a'):
        s35a = run_phase_35a_oracle(args, prepared, train_items)
        if args.phase == '35a' or (not s35a['oracle_gate_passed']):
            s31.save_atomic(args.output / 'summary.json', {
                'phase': args.phase, 'stopped_after_35a': True,
                'oracle_gate_passed': s35a['oracle_gate_passed'],
                'phase35a_oracle': {k: v for k, v in s35a.items() if not k.endswith('_rows')},
            })
            print('STAGE 35A SMOKE COMPLETE' if args.smoke else f"STAGE 35A COMPLETE gate={s35a['oracle_gate_passed']}", flush=True)
            return
    else:
        if not s35a_path.is_file():
            raise RuntimeError('运行 35B/35C 前必须先完成 Phase 35A 门控验证！')
        s35a = json.loads(s35a_path.read_text())
        if not s35a['oracle_gate_passed']:
            raise RuntimeError('Phase 35A Oracle 门槛未通过，拒绝进入学生训练！')

    policy_cfg = s35a['selected_policy_cfg']
    if policy_cfg is None:
        raise RuntimeError('Phase 35A 未选出合格策略！')

    # Phase 35B
    s35b_path = args.output / 'phase35b_cv' / 'summary.json'
    if args.phase in ('all', '35b'):
        s35b = run_phase_35b_cv(args, prepared, train_items, policy_cfg)
        if args.phase == '35b':
            s31.save_atomic(args.output / 'summary.json', {
                'phase': '35b',
                'phase35a_oracle': {k: v for k, v in s35a.items() if not k.endswith('_rows')},
                'phase35b_cv': s35b,
            })
            print('STAGE 35B COMPLETE', flush=True)
            return
    else:
        if not s35b_path.is_file():
            raise RuntimeError('运行 35C 前必须先完成 Phase 35B 内部 4 折 CV！')
        s35b = json.loads(s35b_path.read_text())

    # Phase 35C
    if s35b['policy_cfg'] != policy_cfg or s35b['schedule_steps'] != args.schedule_steps:
        raise ValueError('35B 锁定配置与当前策略不符')
    if args.dev_diag_bank_dir and (args.dev_diag_bank_dir / 'manifest.json').is_file():
        dev_diag_items, _ = load_and_verify_action_dataset(
            args.dev_diag_bank_dir, args.dev_diag_bank_dir / 'manifest.json',
            args, fingerprints, prepared[0], expected_role='dev_eval_only_NEVER_TRAIN',
        )

    s35c = run_phase_35c_eval(
        args, prepared, train_items, dev_diag_items,
        policy_cfg, s35b['locked_steps'], s35b['schedule_steps'],
    )
    s31.save_atomic(args.output / 'summary.json', {
        'phase': args.phase,
        'phase35a_oracle': {k: v for k, v in s35a.items() if not k.endswith('_rows')},
        'phase35b_cv': s35b,
        'phase35c_eval': {k: v for k, v in s35c.items() if k != 'rows'},
    })
    print('STAGE 35 COMPLETE', flush=True)


if __name__ == '__main__':
    main()
