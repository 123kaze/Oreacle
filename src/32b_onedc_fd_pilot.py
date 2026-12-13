#!/usr/bin/env python3
"""第 32B 阶段 Pilot（审核修正版）：64 维无偏子采样有限差分校准 + 无 STE 小规模微调验证。

已完整纳入 6 项上线前审核检查清单：
1. 启动校验：assert hasattr(s32, 'stream_rd') 并核对 Stage 32A config.json 的档位与数据清单哈希。
2. 特征提取一致性断言：在首张图校验 extract_hz_inputs() 与原版 Allocation 捕获的 (h, z) 完全一致。
3. 训练-推理量化图一致性断言：在初始权重与每次检查点均断言 expand8(head_grid8) 与 GainHead.forward
   在 fp32 和 bfloat16 步长域完全一致。
4. Step 1 严格准入门槛（--min-cos 0.30）与 --calibrate-only 开关：无合格估计器直接停止，拒绝盲训。
5. 非零初始点 u_init != 0 局部 FD64 核验：在 2 张校准图上验证估计器在已训练 Antithetic HZ 权重附近依然有效。
6. 保存并评测 Update 0 / 32 / 64 三个同环境检查点（0B / 2B 真实码流）。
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


s32 = load_sibling('diag32a', '32_onedc_grad_diagnosis.py')
assert hasattr(s32, 'stream_rd'), '32_onedc_grad_diagnosis.py 必须是包含 stream_rd 的修正版'
s31, v2, free, fit, base, spatial = s32.s31, s32.v2, s32.free, s32.v2.fit, s32.base, s32.s31.spatial


def head_grid8(net, h, z, mode='hz'):
    """精确提取 GainHead(FreeHeadV2(grid=8)) 上采样前的 8×8 空间网格（支持精确 autograd）。"""
    if mode == 'z':
        h = torch.zeros_like(h)
    elif mode == 'h':
        z = torch.zeros_like(z)
    elif mode == 'h_shuffled_z':
        z = v2.shuffle_z_per_image(z)
    elif mode != 'hz':
        raise ValueError(mode)
    with torch.autocast(device_type=z.device.type, enabled=False):
        features = net.head.semantic(z.detach().float())
        h_grid = F.adaptive_avg_pool2d(h.float(), z.shape[-2:])
        raw = torch.tanh(net.head.fusion(torch.cat((h_grid, features), dim=1)))
        coarse = .5 * (raw - raw.mean(dim=(-2, -1), keepdim=True))
        return free.centered((net.alpha * coarse).clamp(-net.clamp_val, net.clamp_val))


@torch.no_grad()
def verify_grid_consistency(net, h_feat, z_feat, mode='hz'):
    """强制核验训练路径 expand8(head_grid8) 与推理路径 GainHead.forward 严格一致。"""
    was_train = net.training
    net.eval()
    try:
        u_manual = s32.expand8(head_grid8(net, h_feat, z_feat, mode))
        u_orig = net(h_feat, z_feat, mode)
        torch.testing.assert_close(u_manual, u_orig, rtol=1e-5, atol=1e-6)
        if not torch.equal(torch.exp2(u_manual).bfloat16(), torch.exp2(u_orig).bfloat16()):
            raise RuntimeError('训练量化图与正式推理量化图在 bfloat16 步长域不一致！')
        return float((u_manual - u_orig).abs().max())
    finally:
        if was_train:
            net.train()


@torch.no_grad()
def extract_hz_inputs(model, lut, ref, source):
    """仅运行冻结 encoder/hyper_dec 捕获解码端可见特征 (h, z)。"""
    latent, analysis = source
    codec = model.codec_model
    captured = {}

    def cap_z(_layer, _args, output):
        captured['z'] = output[1].detach()

    orig_make_delta = spatial.make_delta

    def cap_h(proxy, config, like):
        captured['h'] = orig_make_delta(proxy, spatial.Step('entropy', 0, 256), like.float()).log2().detach()
        return torch.ones_like(proxy, device=like.device, dtype=like.dtype)

    prior = spatial.SpatialPrior(codec, spatial.Step('entropy', 0, 0), lut)
    hook = codec.hyper_dec.register_forward_hook(cap_z)
    try:
        with patch.object(codec, 'training', False), \
             patch.object(codec.enc, 'forward', return_value=analysis), \
             patch.object(spatial, 'make_delta', new=cap_h), \
             prior.attach(), model.network_context_manager:
            codec._forward_enc(ref, latent)
    finally:
        hook.remove()
    return captured['h'], captured['z']


@torch.no_grad()
def verify_hz_extraction(model, lut, ref, source):
    """核验 extract_hz_inputs() 捕获的 (h, z) 与原版 Allocation 喂给预测头的 (h, z) 比特级一致。"""
    h_fast, z_fast = extract_hz_inputs(model, lut, ref, source)
    seen = {}

    def probe_ctrl(h_in, z_in, _mode):
        seen['h'] = h_in.detach().clone()
        seen['z'] = z_in.detach().clone()
        return torch.zeros_like(h_in)

    latent, analysis = source
    codec = model.codec_model
    t = torch.full((1,), model.conditioning_timestep, dtype=torch.long, device=ref.device)
    alloc = free.Allocation(codec, lut, 'hz', probe_ctrl)
    with patch.object(codec, 'training', False), \
         patch.object(codec.enc, 'forward', return_value=analysis), \
         alloc.attach(), model.network_context_manager:
        model.forward_codec_unet(ref, latent, t, None)
    if not torch.equal(h_fast, seen['h']) or not torch.equal(z_fast, seen['z']):
        raise RuntimeError('extract_hz_inputs 与原版 Allocation 喂给预测头的 (h, z) 不一致！')
    return h_fast, z_fast


@torch.no_grad()
def _zero_symbol_causal_prior(codec, params):
    """按 OneDC 零符号假设在四分块上因果展开 (mu_causal, sigma_causal_raw)，绝不读取主 latent y。"""
    adaptors = (codec.y_spatial_prior_adaptor_1, codec.y_spatial_prior_adaptor_2, codec.y_spatial_prior_adaptor_3)
    scales, means, context, masks = spatial.setup(
        codec, params.detach(), codec.y_spatial_prior_reduction, params.dtype)
    recovered = None
    mu_parts, sc_parts = [], []
    for i, mask in enumerate(masks):
        if i:
            scales, means = spatial.contextual_prediction(codec.y_spatial_prior, adaptors[i - 1], recovered, context)
        mu_part = means * mask
        sc_part = scales * mask
        mu_parts.append(mu_part)
        sc_parts.append(sc_part)
        recovered = mu_part if recovered is None else recovered + mu_part
    mu_causal = (mu_parts[0] + mu_parts[1]) + (mu_parts[2] + mu_parts[3])
    sc_causal = (sc_parts[0] + sc_parts[1]) + (sc_parts[2] + sc_parts[3])
    return mu_causal, sc_causal


@torch.no_grad()
def extract_stage33_priors(model, lut, ref, source, verify_causal=False):
    """提取解码端共享的因果先验 (h, z, mu0, sigma0, mu_causal, sigma_causal) 及特权诊断残差 residual0。

    注意：
    - mu0 / sigma0 来自 separate_prior(y_prior_fusion(hyper_dec(z_hat)))，仅依赖量化后的 z_hat。
    - OneDC 的 y_prior_fusion 无正值激活，GaussianEncoder 实际将尺度裁剪至 [scale_min, scale_max]（默认 [0.11, 64.0]）；
      因此 sigma0 返回与熵编码器一致的有效正标准差，同时在 prior_meta 记录原始尺度统计。
    - residual0 = y - mu0 仅供训练/诊断分析（特权信息），绝不可用于正式解码端推理。
    """
    latent, analysis = source
    codec = model.codec_model
    captured = {}

    def cap_z(_layer, _args, output):
        captured['z'] = output[1].detach()

    orig_make_delta = spatial.make_delta

    def cap_h(proxy, config, like):
        captured['h'] = orig_make_delta(proxy, spatial.Step('entropy', 0, 256), like.float()).log2().detach()
        return torch.ones_like(proxy, device=like.device, dtype=like.dtype)

    prior = spatial.SpatialPrior(codec, spatial.Step('entropy', 0, 0), lut)
    hook = codec.hyper_dec.register_forward_hook(cap_z)
    try:
        with patch.object(codec, 'training', False), \
             patch.object(codec.enc, 'forward', return_value=analysis), \
             patch.object(spatial, 'make_delta', new=cap_h), \
             prior.attach(), model.network_context_manager:
            enc_result, _quant_result, _z_sem = codec._forward_enc(ref, latent)
            y, _z_raw, z_hat, z_vq_indices, params = enc_result
            scales_0_raw, means_0 = codec.separate_prior(params)
            mu_causal, sc_causal_raw = _zero_symbol_causal_prior(codec, params)
    finally:
        hook.remove()

    scale_min = float(getattr(codec.gaussian_encoder, 'scale_min', 0.11))
    scale_max = float(getattr(codec.gaussian_encoder, 'scale_max', 64.0))
    mu0 = means_0.detach().float()
    sigma0_raw = scales_0_raw.detach().float()
    sigma0 = sigma0_raw.clamp(min=scale_min, max=scale_max)
    mu_causal_f = mu_causal.detach().float()
    sigma_causal = sc_causal_raw.detach().float().clamp(min=scale_min, max=scale_max)
    residual0 = (y.detach().float() - mu0)

    if mu0.shape != y.shape or sigma0.shape != y.shape or mu_causal_f.shape != y.shape:
        raise RuntimeError(f'先验维度与主 latent 不一致: mu0={tuple(mu0.shape)} y={tuple(y.shape)}')
    for name, tensor in (('h', captured['h']), ('z', captured['z']), ('mu0', mu0),
                         ('sigma0', sigma0), ('mu_causal', mu_causal_f), ('sigma_causal', sigma_causal),
                         ('residual0', residual0)):
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f'提取的先验张量包含非有限值: {name}')
    if not bool((sigma0 > 0).all()) or not bool((sigma_causal > 0).all()):
        raise RuntimeError('有效高斯标准差必须严格为正')

    causal_verified = False
    if verify_causal:
        # 严格按 _decompress 路径仅从离散索引 z_vq_indices 重建先验，完全不接触 y 或 ref
        with patch.object(codec, 'training', False), model.network_context_manager:
            z_hat_dec = codec.z_vq.indices_to_codes(z_vq_indices)
            if torch.is_autocast_enabled():
                z_hat_dec = z_hat_dec.to(torch.get_autocast_gpu_dtype())
            if not torch.equal(z_hat_dec, z_hat):
                raise RuntimeError('编码端 z_hat 与解码端 indices_to_codes(z_vq_indices) 不一致！')
            params_dec, z_sem_dec = codec.hyper_dec(z_hat_dec)
            params_dec = codec.y_prior_fusion(params_dec)
            scales_dec_raw, means_dec = codec.separate_prior(params_dec)
            mu_c_dec, sc_c_dec = _zero_symbol_causal_prior(codec, params_dec)
            adaptors = (codec.y_spatial_prior_adaptor_1, codec.y_spatial_prior_adaptor_2, codec.y_spatial_prior_adaptor_3)
            proxy_dec = spatial.proxy_entropy(codec, params_dec, adaptors, codec.y_spatial_prior,
                                              codec.y_spatial_prior_reduction, lut)
            h_dec = orig_make_delta(proxy_dec, spatial.Step('entropy', 0, 256), scales_dec_raw.float()).log2().detach()

        checks = [
            ('z_semantic', z_sem_dec.detach(), captured['z']),
            ('h', h_dec, captured['h']),
            ('mu0', means_dec.detach().float(), mu0),
            ('sigma0_raw', scales_dec_raw.detach().float(), sigma0_raw),
            ('mu_causal', mu_c_dec.detach().float(), mu_causal_f),
            ('sigma_causal_raw', sc_c_dec.detach().float(), sc_causal_raw.detach().float()),
        ]
        for cname, dec_t, enc_t in checks:
            if not torch.equal(dec_t, enc_t):
                max_diff = float((dec_t.float() - enc_t.float()).abs().max())
                raise RuntimeError(f'编解码因果先验不一致 ({cname}): max_abs_diff={max_diff:.3e}')
        causal_verified = True

    return {
        'h': captured['h'],
        'z': captured['z'],
        'mu0': mu0,
        'sigma0': sigma0,
        'mu_causal': mu_causal_f,
        'sigma_causal': sigma_causal,
        'residual0': residual0,
        'prior_meta': {
            'scale_min': scale_min,
            'scale_max': scale_max,
            'raw_scale_min': float(sigma0_raw.min()),
            'raw_scale_max': float(sigma0_raw.max()),
            'raw_scale_nonpos_frac': float((sigma0_raw <= 0).float().mean()),
            'raw_scale_below_min_frac': float((sigma0_raw < scale_min).float().mean()),
            'sigma0_mean': float(sigma0.mean()),
            'sigma0_std': float(sigma0.std(unbiased=False)),
            'latent_shape': list(y.shape),
            'uses_quantized_z_hat': True,
            'causal_verified': causal_verified,
        },
    }


@torch.no_grad()
def compute_fd64_with_actions(args, model, metrics, lut, ref, source, base_grid, eps=0.03):
    """在任意起点 base_grid 计算 64 维中心有限差分，并零额外前向完整保存 64×2 分项动作收益。

    明确口径：
    - protocol='fixed_s0'：eval_real_hard_objective 固定全局尺度 s=0（不做 2B 字节搜索）。
    - rate_kind='estimated_bpp_hard_y'：硬量化整数符号的高斯模型估计码率，不是算术编码真实文件字节数。
    - distortion_kind='float_rgb01'：浮点 RGB01 的 LPIPS/DISTS（最终流验证使用 RGB8）。
    """
    if eps <= 0:
        raise ValueError(f'fd eps 必须大于 0，收到 {eps}')
    base_f = base_grid.detach().float()
    base_eval = s32.eval_real_hard_objective(args, model, metrics, lut, ref, source, base_f)

    g_comp = {k: torch.zeros_like(base_f, dtype=torch.float32) for k in ('total', 'lpips', 'dists', 'rate')}
    probes = {k: torch.empty((64, 2), dtype=torch.float64) for k in ('total', 'lpips', 'dists', 'rate')}
    nonzero_total = 0

    for idx in range(64):
        r, c = divmod(idx, 8)
        gm = base_f.clone()
        gp = base_f.clone()
        gm[0, 0, r, c] -= eps
        gp[0, 0, r, c] += eps
        vm = s32.eval_real_hard_objective(args, model, metrics, lut, ref, source, gm)
        vp = s32.eval_real_hard_objective(args, model, metrics, lut, ref, source, gp)
        if vp['total'] != vm['total']:
            nonzero_total += 1
        for k in ('total', 'lpips', 'dists', 'rate'):
            probes[k][idx, 0] = float(vm[k])
            probes[k][idx, 1] = float(vp[k])
            g_comp[k][0, 0, r, c] = (float(vp[k]) - float(vm[k])) / (2.0 * eps)

    baseline = {k: float(base_eval[k]) for k in ('total', 'lpips', 'dists', 'rate')}
    deltas = {k: (probes[k] - baseline[k]).float() for k in ('total', 'lpips', 'dists', 'rate')}
    probes_f32 = {k: probes[k].float() for k in ('total', 'lpips', 'dists', 'rate')}
    gradient = g_comp['total'] - g_comp['total'].mean(dim=(-2, -1), keepdim=True)

    return {
        'gradient': gradient,
        'trace': {
            'eps': float(eps),
            'coordinate_order': 'row_major',
            'action_order': ['minus', 'plus'],
            'protocol': 'fixed_s0',
            'rate_kind': 'estimated_bpp_hard_y',
            'distortion_kind': 'float_rgb01',
            'weights': {
                'lpips_weight': float(args.lpips_weight),
                'dists_weight': float(args.dists_weight),
                'rate_weight': float(args.rate_weight),
            },
            'perturbation': {
                'grid_shape': list(base_f.shape),
                'mode': 'single_coord_add_minus_eps_before_expand8_centered',
                'eps': float(eps),
                'upsample': 'bilinear_32x32_align_corners_false_then_zero_mean',
            },
            'baseline_grid': base_f.cpu(),
            'baseline': baseline,
            'probes': probes_f32,
            'deltas': deltas,
            'component_gradients': {k: v.detach().cpu() for k, v in g_comp.items()},
            'nonzero_total_frac': float(nonzero_total / 64.0),
        },
    }


@torch.no_grad()
def compute_fd64_at(args, model, metrics, lut, ref, source, base_grid, eps=0.03):
    """在任意非零起点 base_grid 上计算精确 64 维逐坐标中心有限差分。"""
    return compute_fd64_with_actions(args, model, metrics, lut, ref, source, base_grid, eps=eps)['gradient']


@torch.no_grad()
def estimate_fd_subcoord(args, model, metrics, lut, ref, source, base_grid, k_dirs, eps, seed):
    """子采样逐坐标 FD：随机抽 K 个互异坐标，每坐标单独按 ±eps 扰动，无偏估计全 64 维 FD。"""
    rng = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(64, generator=rng)[:k_dirs].tolist()
    g = torch.zeros_like(base_grid, dtype=torch.float32)
    scale = 64.0 / float(k_dirs)
    j_vals = []
    nonzero = 0
    for idx in chosen:
        r, c = divmod(idx, 8)
        gp = base_grid.clone()
        gm = base_grid.clone()
        gp[0, 0, r, c] += eps
        gm[0, 0, r, c] -= eps
        vp = s32.eval_real_hard_objective(args, model, metrics, lut, ref, source, gp)
        vm = s32.eval_real_hard_objective(args, model, metrics, lut, ref, source, gm)
        diff = vp['total'] - vm['total']
        if diff != 0.0:
            nonzero += 1
        g[0, 0, r, c] = scale * diff / (2.0 * eps)
        j_vals.append(0.5 * (vp['total'] + vm['total']))
    g = g - g.mean(dim=(-2, -1), keepdim=True)
    return g, {'mean_J': float(statistics.mean(j_vals)), 'nonzero_frac': nonzero / float(k_dirs)}


@torch.no_grad()
def estimate_fd_rademacher(args, model, metrics, lut, ref, source, base_grid, k_dirs, target_rms, seed):
    """按上采样后实际 32×32 RMS 校准的 Rademacher 随机方向 FD。"""
    rng = torch.Generator().manual_seed(seed)
    g = torch.zeros_like(base_grid, dtype=torch.float32)
    j_vals = []
    nonzero = 0
    for _ in range(k_dirs):
        raw_v = (torch.randint(0, 2, (1, 1, 8, 8), generator=rng).float() * 2.0 - 1.0).to(base_grid.device)
        v = raw_v - raw_v.mean(dim=(-2, -1), keepdim=True)
        v_up_std = float(s32.expand8(v).std(unbiased=False))
        if v_up_std <= 0.0:
            continue
        v_unit = v / v_up_std
        pert = target_rms * v_unit
        vp = s32.eval_real_hard_objective(args, model, metrics, lut, ref, source, base_grid + pert)
        vm = s32.eval_real_hard_objective(args, model, metrics, lut, ref, source, base_grid - pert)
        diff = vp['total'] - vm['total']
        if diff != 0.0:
            nonzero += 1
        g += (diff / (2.0 * target_rms)) * v_unit
        j_vals.append(0.5 * (vp['total'] + vm['total']))
    g = g / float(k_dirs)
    g = g - g.mean(dim=(-2, -1), keepdim=True)
    return g, {'mean_J': float(statistics.mean(j_vals)), 'nonzero_frac': nonzero / float(k_dirs)}


def run_step1_calibrate(args, prepared, init_net):
    """Step 1：在 u=0（8 图）和 u_init!=0（2 图）核验各 FD 估计器，按准入门槛决定是否开训。"""
    splits, model, device, metrics, lut, _ = prepared
    out_dir = args.output / 'step1_estimator_check'
    out_dir.mkdir(parents=True, exist_ok=False)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    estimators = {
        'subcoord_K8_e030': ('subcoord', 8, 0.03),
        'subcoord_K16_e030': ('subcoord', 16, 0.03),
        'rademacher_K8_rms015': ('rademacher', 8, 0.015),
        'rademacher_K16_rms015': ('rademacher', 16, 0.015),
        'rademacher_K16_rms008': ('rademacher', 16, 0.008),
    }

    rows = []
    nonzero_init_checks = []
    first_checked = False
    for record in splits['calibration']:
        if record['name'] not in free.ORACLE_IMAGES:
            continue
        stem = Path(record['name']).stem
        exp = free.ImageExperiment(sub_args, model, device, metrics, lut, record)
        if not first_checked:
            h0, z0 = verify_hz_extraction(model, lut, exp.ref, exp.source)
            grid_diff = verify_grid_consistency(init_net, h0, z0, 'hz')
            print(f'[32B-Check] extract_hz & grid8 consistency PASSED! max_abs_diff={grid_diff:.2e}', flush=True)
            first_checked = True

        zero_grid = torch.zeros((1, 1, 8, 8), device=device, dtype=torch.float32)
        ref_npz = args.stage32a_dir / 'grad_diagnosis' / stem / 'grads.npz'
        g_ref = torch.from_numpy(np.load(ref_npz)['g_fd_0.03_total']).to(device).float()

        nat_row = {**exp.native_row, **s32.stream_rd(args, exp.native_row)}
        u2_row = s31.measure_compact(exp, 'uniform_2', 'uniform', None, 2)
        u2_row.update(s32.stream_rd(args, u2_row))

        row = {'image': exp.name, 'native': nat_row, 'uniform_2': u2_row, 'cosines': {}, 'nonzero': {}, 'norms': {}}
        u_ref = s32.normalize_to_std(-g_ref, args.check_step_std)
        r_ref = s31.measure_compact(exp, 'exact_fd64_2B', 'oracle', u_ref, 2)
        r_ref.update(s32.stream_rd(args, r_ref))
        row['exact_fd64'] = r_ref

        for idx, (ename, (kind, k_dirs, param)) in enumerate(estimators.items()):
            seed = 32500 + int(stem) * 100 + idx
            if kind == 'subcoord':
                g_hat, diag = estimate_fd_subcoord(args, model, metrics, lut, exp.ref, exp.source, zero_grid, k_dirs, param, seed)
            else:
                g_hat, diag = estimate_fd_rademacher(args, model, metrics, lut, exp.ref, exp.source, zero_grid, k_dirs, param, seed)
            row['cosines'][ename] = s32.cosine(g_hat, g_ref)
            row['nonzero'][ename] = diag['nonzero_frac']
            row['norms'][ename] = s32.grad_norm(g_hat)
            u32 = s32.normalize_to_std(-g_hat, args.check_step_std)
            res = s31.measure_compact(exp, f'{ename}_2B', 'oracle', u32, 2)
            res.update(s32.stream_rd(args, res))
            row[ename] = res
        rows.append(row)

        # 在前 2 张校准图上额外检验非零初始点 u_init != 0 附近的 FD64 vs subcoord_K16 一致性
        if len(nonzero_init_checks) < 2:
            h_f, z_f = extract_hz_inputs(model, lut, exp.ref, exp.source)
            u_init = head_grid8(init_net, h_f, z_f, 'hz').detach()
            g_fd64_init = compute_fd64_at(args, model, metrics, lut, exp.ref, exp.source, u_init, eps=0.03)
            g_sub16_init, _ = estimate_fd_subcoord(args, model, metrics, lut, exp.ref, exp.source, u_init, 16, 0.03, 32900 + int(stem))
            g_rad16_init, _ = estimate_fd_rademacher(args, model, metrics, lut, exp.ref, exp.source, u_init, 16, 0.015, 32900 + int(stem))
            chk = {
                'image': exp.name,
                'u_init_std': float(s32.expand8(u_init).std(unbiased=False)),
                'fd64_norm_at_u_init': s32.grad_norm(g_fd64_init),
                'cos_subcoordK16_at_u_init': s32.cosine(g_sub16_init, g_fd64_init),
                'cos_rademacherK16_at_u_init': s32.cosine(g_rad16_init, g_fd64_init),
            }
            nonzero_init_checks.append(chk)
            print(f"[32B-NonZeroInit] {exp.name} u_std={chk['u_init_std']:.4f} "
                  f"cos_sub16={chk['cos_subcoordK16_at_u_init']:+.3f} cos_rad16={chk['cos_rademacherK16_at_u_init']:+.3f}", flush=True)

    summary_means = {}
    for lbl in ('native', 'uniform_2', 'exact_fd64', *estimators.keys()):
        summary_means[lbl] = {
            k: float(statistics.mean(r[lbl][k] for r in rows))
            for k in ('actual_bytes', 'lpips', 'dists', 'psnr_db', 'rd_stream_y')
        }
        if lbl in estimators:
            summary_means[lbl]['mean_cos_vs_fd64'] = float(statistics.mean(r['cosines'][lbl] for r in rows))
            summary_means[lbl]['mean_nonzero_frac'] = float(statistics.mean(r['nonzero'][lbl] for r in rows))
            summary_means[lbl]['mean_grad_norm'] = float(statistics.mean(r['norms'][lbl] for r in rows))
            summary_means[lbl]['matched_n'] = sum(
                abs(r[lbl]['actual_bytes'] - r['native']['actual_bytes']) <= args.byte_tolerance for r in rows
            )

    eligible = [
        name for name in estimators
        if summary_means[name]['mean_cos_vs_fd64'] >= args.min_cos
        and summary_means[name]['mean_grad_norm'] > 0
    ]
    if args.force_estimator:
        selected = args.force_estimator
        passed = True
    elif eligible:
        selected = max(eligible, key=lambda n: (summary_means[n]['mean_cos_vs_fd64'], -summary_means[n]['rd_stream_y']))
        passed = True
    else:
        selected = None
        passed = False

    summary = {
        'passed_admission_gate': passed,
        'min_cos_gate': args.min_cos,
        'eligible_estimators': eligible,
        'selected_estimator': selected,
        'selected_config': None if selected is None else {
            'kind': estimators[selected][0], 'k_dirs': estimators[selected][1], 'param': estimators[selected][2]
        },
        'nonzero_init_checks': nonzero_init_checks,
        'means': summary_means,
        'rows': rows,
    }
    s31.save_atomic(out_dir / 'summary.json', summary)
    print(f"[32B-Step1] passed={passed} eligible={eligible} selected={selected}", flush=True)
    return selected, (None if selected is None else estimators[selected]), summary


def run_step2_pilot_train(args, prepared, init_net, est_name, est_cfg):
    """Step 2：保存并评测 upd 0 / 32 / 64，仅在 DIV2K 训练集上无 STE 有限差分微调。"""
    from safetensors.torch import save_file

    splits, model, device, metrics, lut, _ = prepared
    kind, k_dirs, param = est_cfg
    if args.pilot_k is not None:
        k_dirs = args.pilot_k

    net = init_net.eval()
    eval_summaries = {}

    # 1) 同环境评测并保存 Update 0 初始 Antithetic 权重基准
    ckpt0 = args.output / 'hz_upd000.safetensors'
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, ckpt0)
    ev0 = s31.eval_heads_compact(args, prepared, args.output / 'eval_upd000', {'hz': net})
    eval_summaries['upd000'] = {k: v for k, v in ev0.items() if k != 'rows'}

    net.train()
    total_crops = args.updates * args.accumulation
    plan = fit.choose_crops(splits['train'], args.crop_size, total_crops, args.seed + 32800)
    s31.save_atomic(args.output / 'pilot_plan.json', [[r['name'], x, y] for r, x, y in plan])

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.updates), eta_min=args.lr * args.min_lr_ratio)

    eval_steps = sorted({int(x) for x in args.eval_updates.split(',') if x.strip() and int(x) > 0})
    history = []
    seen = set()
    optimizer.zero_grad(set_to_none=True)
    t_start = time.perf_counter()

    for i, item in enumerate(plan):
        crop_seed = args.seed + 32800 + i + 1
        torch.manual_seed(crop_seed)
        ref = fit.train_tensor(item, args.crop_size, device, seen)
        source = free.source_for(model, ref, crop_seed)
        h_feat, z_feat = extract_hz_inputs(model, lut, ref, source)

        u_grid = head_grid8(net, h_feat, z_feat, mode='hz')
        u_det = u_grid.detach()

        if kind == 'subcoord':
            g_fd, diag = estimate_fd_subcoord(args, model, metrics, lut, ref, source, u_det, k_dirs, param, crop_seed * 17)
        else:
            g_fd, diag = estimate_fd_rademacher(args, model, metrics, lut, ref, source, u_det, k_dirs, param, crop_seed * 17)

        surrogate = (u_grid * g_fd.detach()).sum()
        (surrogate / args.accumulation).backward()

        u_up = s32.expand8(u_det)
        row = {
            'crop': i + 1,
            'update': (i + 1) // args.accumulation,
            'mean_J': diag['mean_J'],
            'fd_nonzero_frac': diag['nonzero_frac'],
            'g_fd_norm': s32.grad_norm(g_fd),
            'offset_std': float(u_up.std(unbiased=False)),
            'offset_max_abs': float(u_up.abs().max()),
            'bf16_active_frac': float((torch.exp2(u_up).to(torch.bfloat16) != 1.0).float().mean()),
            'lr': float(optimizer.param_groups[0]['lr']),
        }

        if (i + 1) % args.accumulation == 0:
            upd = (i + 1) // args.accumulation
            gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
            row['param_grad_norm'] = gn
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            if upd % 8 == 0 or upd in eval_steps or upd == 1:
                elapsed = time.perf_counter() - t_start
                print(f"[32B-Step2 {est_name}] upd {upd}/{args.updates} ({elapsed:.0f}s) "
                      f"mean_J={row['mean_J']:.5f} std={row['offset_std']:.4f} act={row['bf16_active_frac']*100:.1f}% "
                      f"g_fd={row['g_fd_norm']:.3f} p_gn={gn:.4f} lr={row['lr']:.2e}", flush=True)

            if upd in eval_steps:
                # 每次检查点均重验训练-推理量化图严格一致
                verify_grid_consistency(net, h_feat, z_feat, 'hz')
                ckpt = args.output / f'hz_upd{upd:03d}.safetensors'
                save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, ckpt)
                net.eval()
                ev = s31.eval_heads_compact(args, prepared, args.output / f'eval_upd{upd:03d}', {'hz': net})
                eval_summaries[f'upd{upd:03d}'] = {k: v for k, v in ev.items() if k != 'rows'}
                net.train()

        history.append(row)

    s31.save_atomic(args.output / 'pilot_train.json', {
        'estimator': est_name,
        'estimator_config': {'kind': kind, 'k_dirs': k_dirs, 'param': param},
        'init_weights': str(args.init_weights),
        'history': history,
        'eval_summaries': eval_summaries,
    })
    return eval_summaries


def main():
    from safetensors.torch import load_file

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest',
                'stage32a-dir', 'init-weights', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=1.8)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--lpips-weight', type=float, default=1.0)
    parser.add_argument('--dists-weight', type=float, default=1.0)
    parser.add_argument('--rate-weight', type=float)
    parser.add_argument('--check-step-std', type=float, default=0.015)
    parser.add_argument('--min-cos', type=float, default=0.30)
    parser.add_argument('--force-estimator', type=str, default='')
    parser.add_argument('--calibrate-only', action='store_true')
    parser.add_argument('--pilot-k', type=int, default=None)
    parser.add_argument('--crop-size', type=int, default=512)
    parser.add_argument('--updates', type=int, default=64)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--eval-updates', type=str, default='32,64')
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--min-lr-ratio', type=float, default=0.2)
    args = parser.parse_args()

    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if args.output.exists():
        parser.error('输出目录已存在')

    # 核对 Stage 32A 配置一致性
    cfg32a = json.loads((args.stage32a_dir / 'config.json').read_text())
    if (cfg32a['checkpoint_lambda'] != args.checkpoint_lambda
            or cfg32a['manifest_sha256'] != base.sha256(args.manifest)):
        parser.error('stage32a-dir 与当前档位或数据清单哈希不一致')

    prepared = free.prepare(args)
    args.output.mkdir(parents=True, exist_ok=False)
    s31.save_atomic(args.output / 'config.json', {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'manifest_sha256': base.sha256(args.manifest),
        'stage32a_config': cfg32a,
        'device': torch.cuda.get_device_name(),
    })

    semantic_channels = prepared[1].codec_model.hyper_dec.feat_in[0].out_channels
    init_net = s31.GainHead(semantic_channels, grid=8, alpha=8.0).to(prepared[2])
    init_net.load_state_dict(load_file(args.init_weights), strict=True)

    est_name, est_cfg, s1 = run_step1_calibrate(args, prepared, init_net)
    if args.calibrate_only or est_name is None:
        s31.save_atomic(args.output / 'summary.json', {
            'step1_estimator_check': {k: v for k, v in s1.items() if k != 'rows'},
            'step2_pilot_evals': None,
            'stopped_after_step1': True,
        })
        print('STAGE 32B STOPPED AFTER STEP 1', flush=True)
        return

    s2 = run_step2_pilot_train(args, prepared, init_net, est_name, est_cfg)
    s31.save_atomic(args.output / 'summary.json', {
        'step1_estimator_check': {k: v for k, v in s1.items() if k != 'rows'},
        'step2_pilot_evals': s2,
        'stopped_after_step1': False,
    })
    print('STAGE 32B PILOT COMPLETE', flush=True)


if __name__ == '__main__':
    main()
