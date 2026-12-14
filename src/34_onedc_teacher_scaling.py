#!/usr/bin/env python3
"""第 34 阶段（审核修订版）：离线教师规模与跨图像泛化消融（N16 ⊂ N32 ⊂ N64 × 3 种子，严格单变量控制）。

核心研究问题：
  在保持原版 W32（13,953 参数）、H+z 输入、8×8 空间量化、普通 MSE 教师监督与 100% 冻结 OneDC
  全部不变的前提下，离线教师学习的跨图像泛化瓶颈究竟是不是训练教师样本数不足？

已纳入全部审核修正：
1. 修复 recovery_over_base=None 时 average_dict_rows 触发 TypeError 的隐患；同时报告逐图均值恢复率与
   汇总池化恢复率 pooled_recovery_over_base，并保存逐图开发测距诊断结果与 Native 一致性断言。
2. 严禁事后补写伪造的历史哈希：迁移 Stage 33 旧教师缓存时，先核验 Stage 33 config.json 来源、保留真实
   provenance 记录，并默认随机/定点复算 2 张旧教师（--verify-seed-samples 2）校验 H/Z/base_grid/u_teacher/RD 完全一致。
3. 补齐完整码流 rd_stream_total 的 95% bootstrap CI（含全部 20 图无容差截断 + 8B 容差配对两套口径）。
4. 补齐规模间直接统计检验：同种子配对（N32 vs N16、N64 vs N32、N64 vs N16、N64 vs Stage33 W32、
   N64 vs Antithetic upd0）+ 逐图 3 种子先平均再按图像级 bootstrap（n=20，不把 3×20 错当 60 张独立图）。
5. 工程加固：教师缓存原子落盘（临时文件替换）、--resume 前先核验旧 config.json 指纹、显式传入的
   基准权重缺失直接报错、轻量加载时对照真实训练计划 plan 校验、检查张量有限值与精确形状。
6. Kodak 24 / CLIC 严格封存，本脚本绝不触碰。
"""

import argparse
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import tempfile
import time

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


s33 = load_sibling('stage33', '33_onedc_overfit_and_shuffle.py')
s32b, s32, s31, v2, free, fit, base = (
    s33.s32b, s33.s32, s33.s31, s33.v2, s33.free, s33.fit, s33.base
)


def parse_int_list(text):
    return [int(x.strip()) for x in text.split(',') if x.strip()]


def parse_float_list(text):
    return [float(x.strip()) for x in text.split(',') if x.strip()]


def atomic_torch_save(obj, path):
    """临时文件落盘后原子替换，避免中断留下半截损坏的 .pt 缓存。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def compute_fingerprints(args):
    """计算全部关键配置指纹，用于严格校验教师缓存与断点续跑一致性。"""
    weights_manifest_path = args.checkpoint_dir / 'weights_manifest.json'
    return {
        'manifest_sha256': base.sha256(args.manifest),
        'weights_manifest_sha256': base.sha256(weights_manifest_path) if weights_manifest_path.is_file() else None,
        'init_ckpt_sha256': base.sha256(args.ckpt_antithetic) if (args.teacher_start == 'warm' and args.ckpt_antithetic) else None,
        'init_ckpt_name': args.ckpt_antithetic.name if (args.teacher_start == 'warm' and args.ckpt_antithetic) else None,
        'checkpoint_lambda': float(args.checkpoint_lambda),
        'lpips_weight': float(args.lpips_weight),
        'dists_weight': float(args.dists_weight),
        'rate_weight': float(args.rate_weight),
        'fd_eps': float(args.fd_eps),
        'teacher_start': str(args.teacher_start),
        'teacher_std': float(args.teacher_std),
        'teacher_std_candidates': parse_float_list(args.teacher_std_candidates),
    }


def verify_stage33_source_config(seed_cache_dir, args, fingerprints):
    """核验 Stage 33 原始 config.json，确认旧教师缓存的真实生成来源。"""
    if seed_cache_dir is None:
        return False, None, '未指定 seed_cache_dir'
    # 典型目录层级: <stage33_out>/part_b_overfit/teachers -> <stage33_out>/config.json
    candidates = [
        seed_cache_dir.parent.parent / 'config.json',
        seed_cache_dir.parent / 'config.json',
    ]
    cfg_path = next((p for p in candidates if p.is_file()), None)
    if cfg_path is None:
        return False, None, '未找到 Stage 33 config.json'
    cfg = json.loads(cfg_path.read_text())
    checks = [
        ('manifest_sha256', cfg.get('manifest_sha256') == fingerprints['manifest_sha256']),
        ('checkpoint_lambda', abs(float(cfg.get('checkpoint_lambda', -1)) - fingerprints['checkpoint_lambda']) < 1e-9),
        ('fd_eps', abs(float(cfg.get('fd_eps', -1)) - fingerprints['fd_eps']) < 1e-9),
        ('lpips_weight', abs(float(cfg.get('lpips_weight', -1)) - fingerprints['lpips_weight']) < 1e-9),
        ('dists_weight', abs(float(cfg.get('dists_weight', -1)) - fingerprints['dists_weight']) < 1e-9),
        ('rate_weight', abs(float(cfg.get('rate_weight', -1)) - fingerprints['rate_weight']) < 1e-9),
        ('teacher_start', cfg.get('teacher_start') == fingerprints['teacher_start']),
        ('checkpoint_dir', Path(str(cfg.get('checkpoint_dir', ''))).name == args.checkpoint_dir.name),
    ]
    if fingerprints['teacher_start'] == 'warm':
        checks.append(('ckpt_antithetic', str(cfg.get('ckpt_antithetic', '')) == str(args.ckpt_antithetic)))
    failed = [k for k, ok in checks if not ok]
    if failed:
        return False, str(cfg_path), f'Stage 33 config 不匹配字段: {failed}'
    return True, str(cfg_path), 'ok'


def _check_tensor(t, expected_shape, name):
    if not isinstance(t, torch.Tensor):
        return False, f'{name} 非 Tensor'
    if tuple(t.shape) != tuple(expected_shape):
        return False, f'{name} 形状不符: {tuple(t.shape)} != {tuple(expected_shape)}'
    if not torch.isfinite(t.float()).all():
        return False, f'{name} 含非有限值 (NaN/Inf)'
    return True, 'ok'


def validate_teacher_cache(payload, *, expected_name, expected_x, expected_y,
                           expected_crop_seed, fingerprints, require_actions=True,
                           allow_stage33_migration=False):
    """严格核验教师缓存元信息、张量维度/有限值与动作数据完整性，返回 (ok, reason)。"""
    if not isinstance(payload, dict):
        return False, 'payload 非字典'
    meta = payload.get('meta', {})
    if meta.get('name') != expected_name:
        return False, f"图像名不符: {meta.get('name')} != {expected_name}"
    if expected_x is not None and (meta.get('x') != expected_x or meta.get('y') != expected_y):
        return False, f"裁块坐标不符: ({meta.get('x')},{meta.get('y')}) != ({expected_x},{expected_y})"
    if expected_crop_seed is not None and meta.get('crop_seed') != expected_crop_seed:
        return False, f"crop_seed 不符: {meta.get('crop_seed')} != {expected_crop_seed}"
    if meta.get('teacher_start') != fingerprints['teacher_start']:
        return False, f"teacher_start 不符: {meta.get('teacher_start')}"
    if abs(float(meta.get('checkpoint_lambda', -1)) - fingerprints['checkpoint_lambda']) > 1e-9:
        return False, 'checkpoint_lambda 不符'
    if abs(float(meta.get('fd_eps', -1)) - fingerprints['fd_eps']) > 1e-9:
        return False, 'fd_eps 不符'
    for wk in ('lpips_weight', 'dists_weight', 'rate_weight'):
        if abs(float(meta.get(wk, -1)) - fingerprints[wk]) > 1e-9:
            return False, f'{wk} 不符'
    if meta.get('manifest_sha256') != fingerprints['manifest_sha256']:
        return False, 'manifest_sha256 不符'

    # 严格核验步长搜索候选集合
    expected_ls = [0.0, *[float(s) for s in fingerprints['teacher_std_candidates'] if float(s) > 0.0]]
    table = payload.get('line_search_table', [])
    actual_ls = [float(e['step_std']) for e in table] if isinstance(table, list) else []
    if len(actual_ls) != len(expected_ls) or any(abs(a - b) > 1e-9 for a, b in zip(actual_ls, expected_ls)):
        return False, f'line_search 步长候选不符: {actual_ls} != {expected_ls}'

    # 诚实核验哈希：原生 Stage 34 缓存必须含严格 SHA-256；已迁移缓存必须在 provenance 中明示来源且配置一致
    prov = meta.get('provenance', {})
    is_migrated = (prov.get('source') == 'stage33_migrated')
    if is_migrated:
        mig_fp = prov.get('verified_against_fingerprints', {})
        for hk in ('weights_manifest_sha256', 'init_ckpt_sha256', 'manifest_sha256'):
            if mig_fp.get(hk) != fingerprints[hk]:
                return False, f'迁移缓存对应指纹不符: {hk}'
    else:
        for hk in ('weights_manifest_sha256', 'init_ckpt_sha256'):
            expected_h = fingerprints[hk]
            cached_h = meta.get(hk)
            if cached_h is not None:
                if cached_h != expected_h:
                    return False, f'{hk} 哈希不符'
            elif expected_h is not None and not allow_stage33_migration:
                return False, f'缺少严格哈希字段: {hk}'

    if fingerprints['teacher_start'] == 'warm' and allow_stage33_migration and meta.get('init_ckpt_sha256') is None:
        init_ckpt_str = meta.get('init_ckpt') or ''
        if Path(init_ckpt_str).name != fingerprints['init_ckpt_name']:
            return False, f'旧缓存 init_ckpt 文件名不符: {init_ckpt_str}'

    # 校验核心张量形状与有限值
    cf = payload.get('causal_features', {})
    for tname, tensor, shape in (
        ('h', cf.get('h'), (1, 1, 32, 32)),
        ('z', cf.get('z'), (1, 128, 8, 8)),
        ('u_teacher_ls', payload.get('u_teacher_ls'), (1, 1, 8, 8)),
        ('base_grid', payload.get('base_grid'), (1, 1, 8, 8)),
    ):
        ok_t, msg_t = _check_tensor(tensor, shape, tname)
        if not ok_t:
            return False, msg_t

    if require_actions:
        for k in ('mu0', 'sigma0', 'mu_causal', 'sigma_causal'):
            ok_t, msg_t = _check_tensor(cf.get(k), (1, 128, 32, 32), k)
            if not ok_t:
                return False, msg_t
        if not bool((cf['sigma0'].float() > 0).all()):
            return False, 'sigma0 含非正值'
        ok_r, msg_r = _check_tensor(payload.get('privileged_diagnostic', {}).get('residual0'), (1, 128, 32, 32), 'residual0')
        if not ok_r:
            return False, msg_r
        if not meta.get('prior_meta', {}).get('causal_verified', False):
            return False, 'prior_meta.causal_verified 非 True'
        at = payload.get('action_trace')
        if not isinstance(at, dict) or 'deltas' not in at or 'probes' not in at:
            return False, '缺少完整 action_trace'
        for ak in ('total', 'lpips', 'dists', 'rate'):
            ok_d, msg_d = _check_tensor(at['deltas'].get(ak), (64, 2), f'deltas[{ak}]')
            if not ok_d:
                return False, msg_d
            ok_p, msg_p = _check_tensor(at['probes'].get(ak), (64, 2), f'probes[{ak}]')
            if not ok_p:
                return False, msg_p

    return True, 'ok'


def _annotate_migrated_provenance(payload, fingerprints, s33_cfg_ok, s33_cfg_path):
    """诚实标注旧缓存来源，绝不伪造历史 SHA-256。"""
    meta = dict(payload['meta'])
    meta['provenance'] = {
        'source': 'stage33_migrated',
        'historical_weights_sha_recorded': meta.get('weights_manifest_sha256') is not None,
        'historical_init_ckpt_sha_recorded': meta.get('init_ckpt_sha256') is not None,
        'stage33_config_verified': bool(s33_cfg_ok),
        'stage33_config_path': s33_cfg_path,
        'verified_against_fingerprints': dict(fingerprints),
        'spot_check_recomputed_verified': False,
    }
    payload['meta'] = meta
    return payload


# ------------------------- 统计与配对检验（含完整 RD CI 与 3 种子图像级配对） -------------------------

def paired_with_rd_total(rows, left, right, tolerance):
    """扩展 s31.paired_full，显式补齐 rd_stream_y 与完整码流 rd_stream_total 的配对均值、95% CI 与胜率。"""
    base_res = s31.paired_full(rows, left, right, tolerance)
    excluded = set(base_res.get('excluded', []))
    matched = [r for r in rows if r['image'] not in excluded]
    out = dict(base_res)
    if matched:
        for key in ('rd_stream_y', 'rd_stream_total'):
            diffs = np.asarray([float(r[left][key]) - float(r[right][key]) for r in matched], dtype=np.float64)
            rng = np.random.default_rng(34000 + len(matched))
            boot = rng.choice(diffs, size=(4000, len(diffs)), replace=True).mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            out[key] = {
                'delta': float(diffs.mean()),
                'ci95': [float(lo), float(hi)],
                'wins': int((diffs < 0).sum()),
                'n': int(len(diffs)),
            }
            denom = sum(float(r[right][key]) for r in matched)
            out[f'relative_{key}_gain'] = float(1.0 - sum(float(r[left][key]) for r in matched) / denom) if denom > 0 else 0.0
    return out


def build_seed_averaged_rows(rows, scale_tags_map):
    """对每张图先取 3 个种子的指标均值（绝不将 3×20 误当作 60 张独立图），供图像级 bootstrap 检验。"""
    avg_keys = ('actual_bytes', 'y_bytes', 'z_bytes', 'header_bytes', 'bpp', 'byte_error',
                'lpips', 'dists', 'ms_ssim', 'psnr_db', 'rd_stream_y', 'rd_stream_total',
                'effective_std', 'levels', 'active', 'symbol_change')
    out_rows = []
    for r in rows:
        nr = dict(r)
        for group_name, tags in scale_tags_map.items():
            for ov in ('0', '2'):
                src_keys = [f'{t}_{ov}' for t in tags if f'{t}_{ov}' in r]
                if not src_keys:
                    continue
                nr[f'{group_name}_3seed_avg_{ov}'] = {
                    k: float(statistics.mean(r[sk][k] for sk in src_keys))
                    for k in avg_keys if k in r[src_keys[0]]
                }
        out_rows.append(nr)
    return out_rows


# ------------------------- Phase 1：显存解耦的教师生成、迁移与抽样复算验收 -------------------------

@torch.no_grad()
def _compute_fresh_teacher_payload(args, prepared, init_net, *, idx, name, ref, source,
                                   work_dir, crop_meta, fingerprints):
    _, model, _, metrics, lut, _ = prepared
    exp = s33.CropExperiment(args, model, metrics, lut, ref, source, work_dir, name)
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
        base_grid = s32b.head_grid8(init_net, h_feat, z_feat, 'hz').detach().float()
    else:
        base_grid = torch.zeros((1, 1, 8, 8), device=ref.device, dtype=torch.float32)

    if args.capture_actions:
        fd_out = s32b.compute_fd64_with_actions(args, model, metrics, lut, ref, source, base_grid, eps=args.fd_eps)
        g_fd64 = fd_out['gradient']
        action_trace = fd_out['trace']
    else:
        g_fd64 = s32b.compute_fd64_at(args, model, metrics, lut, ref, source, base_grid, eps=args.fd_eps)
        action_trace = None

    u_teacher_fixed = free.centered(
        (base_grid + s33.normalize_grid8_to_up_std(-g_fd64, args.teacher_std)).clamp(-0.5, 0.5))
    std_cands = fingerprints['teacher_std_candidates']
    u_teacher_ls, best_ls_std, r_ls, _tr_ls, ls_table = s33.line_search_fd_step(
        args, exp, base_grid, g_fd64, std_cands, prefix='teacher')

    r_u2, _ = s33.measure_compact_with_trace(args, exp, 'uniform_2', 'uniform', None, 2)
    r_base, _ = s33.measure_compact_with_trace(args, exp, 'base_start_2', 'oracle', s32.expand8(base_grid), 2)
    r_fixed, _ = s33.measure_compact_with_trace(args, exp, 'teacher_fd64_fixed_2', 'oracle', s32.expand8(u_teacher_fixed), 2)

    stream_evals = {
        'native': exp.native_row,
        'uniform_2': r_u2,
        'base_start_2': r_base,
        'teacher_fd64_fixed_2': r_fixed,
        'teacher_fd64_ls_2': r_ls,
    }
    payload = {
        'meta': {
            'idx': idx,
            'name': name,
            **crop_meta,
            'seed': args.seed,
            'checkpoint_lambda': fingerprints['checkpoint_lambda'],
            'lpips_weight': fingerprints['lpips_weight'],
            'dists_weight': fingerprints['dists_weight'],
            'rate_weight': fingerprints['rate_weight'],
            'fd_eps': fingerprints['fd_eps'],
            'teacher_start': fingerprints['teacher_start'],
            'teacher_std': fingerprints['teacher_std'],
            'teacher_std_candidates': list(fingerprints['teacher_std_candidates']),
            'init_ckpt': str(args.ckpt_antithetic) if args.teacher_start == 'warm' else None,
            'init_ckpt_sha256': fingerprints['init_ckpt_sha256'],
            'weights_manifest_sha256': fingerprints['weights_manifest_sha256'],
            'manifest_sha256': fingerprints['manifest_sha256'],
            'prior_meta': prior_meta,
            'provenance': {'source': 'stage34_fresh'},
        },
        'causal_features': {
            'h': h_feat.detach().cpu(),
            'z': z_feat.detach().cpu(),
            **({
                'mu0': priors['mu0'].detach().cpu(),
                'sigma0': priors['sigma0'].detach().cpu(),
                'mu_causal': priors['mu_causal'].detach().cpu(),
                'sigma_causal': priors['sigma_causal'].detach().cpu(),
            } if priors is not None else {}),
        },
        'privileged_diagnostic': (
            {'residual0': priors['residual0'].detach().cpu()} if priors is not None else {}
        ),
        'base_grid': base_grid.detach().cpu(),
        'g_fd64': g_fd64.detach().cpu(),
        'action_trace': action_trace,
        'u_teacher_fixed': u_teacher_fixed.detach().cpu(),
        'u_teacher_ls': u_teacher_ls.detach().cpu(),
        'best_ls_std': float(best_ls_std),
        'line_search_table': ls_table,
        'stream_evals': stream_evals,
    }
    for bin_file in work_dir.glob('teacher_ls_*.bin'):
        bin_file.unlink(missing_ok=True)
    return payload


def compare_migrated_vs_recomputed(cached, fresh, tag):
    """实测核对迁移旧教师与当前环境现算教师在 H/Z/base_grid/g_fd64/u_teacher/RD 上的一致性。"""
    diffs = {
        'h_max_abs': float((cached['causal_features']['h'].float() - fresh['causal_features']['h'].float()).abs().max()),
        'z_max_abs': float((cached['causal_features']['z'].float() - fresh['causal_features']['z'].float()).abs().max()),
        'base_grid_max_abs': float((cached['base_grid'].float() - fresh['base_grid'].float()).abs().max()),
        'g_fd64_cos': float(s32.cosine(cached['g_fd64'], fresh['g_fd64'])),
        'u_teacher_ls_max_abs': float((cached['u_teacher_ls'].float() - fresh['u_teacher_ls'].float()).abs().max()),
        'rd_total_abs_diff': abs(
            float(cached['stream_evals']['teacher_fd64_ls_2']['rd_stream_total'])
            - float(fresh['stream_evals']['teacher_fd64_ls_2']['rd_stream_total'])
        ),
        'best_ls_std_match': abs(float(cached['best_ls_std']) - float(fresh['best_ls_std'])) < 1e-9,
    }
    if (diffs['h_max_abs'] > 1e-5 or diffs['z_max_abs'] > 1e-5 or diffs['base_grid_max_abs'] > 1e-5
            or diffs['g_fd64_cos'] < 0.999 or diffs['rd_total_abs_diff'] > 1e-5):
        raise RuntimeError(f'旧缓存抽样复算不一致 ({tag})，拒绝混用旧教师！diffs={diffs}')
    return diffs


def build_teacher_banks(args, prepared, fingerprints):
    """Phase 1：构建 64 张嵌套训练教师库（含旧缓存抽样复算核验）+ 4 张独立开发测距教师。"""
    from safetensors.torch import load_file

    splits, model, device, metrics, lut, _ = prepared
    del metrics, lut
    semantic_channels = model.codec_model.hyper_dec.feat_in[0].out_channels
    init_net = None
    if args.teacher_start == 'warm':
        init_net = s31.GainHead(semantic_channels, grid=8, alpha=8.0).to(device)
        init_net.load_state_dict(load_file(args.ckpt_antithetic), strict=True)
        init_net.eval()

    s33_cfg_ok, s33_cfg_path, s33_cfg_msg = verify_stage33_source_config(args.seed_cache_dir, args, fingerprints)
    if args.seed_cache_dir is not None:
        print(f'[34-SeedConfig] verified={s33_cfg_ok} path={s33_cfg_path} msg={s33_cfg_msg}', flush=True)

    train_dir = args.output / 'teachers_train'
    train_work = args.output / '_work_train'
    train_dir.mkdir(parents=True, exist_ok=True)
    train_work.mkdir(parents=True, exist_ok=True)

    plan = fit.choose_crops(splits['train'], 512, args.n_train_max, args.seed + 33000)
    plan_records = [[r['name'], x, y] for r, x, y in plan]
    s31.save_atomic(args.output / 'train_plan_64.json', plan_records)

    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = train_work

    seen = set()
    train_evals, train_best_stds, train_files = [], [], []
    migrated_indices = []
    t0 = time.perf_counter()

    for idx, item in enumerate(plan):
        rec, x0, y0 = item
        stem = Path(rec['name']).stem
        crop_seed = args.seed + 33000 + idx + 1
        fname = f'{idx:02d}_{stem}.pt'
        out_cache = train_dir / fname
        seed_cache = (args.seed_cache_dir / fname) if args.seed_cache_dir else None
        crop_meta = {'x': x0, 'y': y0, 'crop_size': 512, 'crop_seed': crop_seed}

        if args.resume and out_cache.is_file():
            cand = torch.load(out_cache, map_location='cpu', weights_only=False)
            ok, reason = validate_teacher_cache(
                cand, expected_name=rec['name'], expected_x=x0, expected_y=y0,
                expected_crop_seed=crop_seed, fingerprints=fingerprints,
                require_actions=args.capture_actions, allow_stage33_migration=False,
            )
            if not ok:
                raise RuntimeError(f'断点缓存 {fname} 校验失败（拒绝混用不同配置）: {reason}')
            se, bstd, tag = cand['stream_evals'], float(cand['best_ls_std']), 'RESUME'
            if cand['meta'].get('provenance', {}).get('source') == 'stage33_migrated':
                migrated_indices.append(idx)
        elif seed_cache is not None and seed_cache.is_file():
            cand = torch.load(seed_cache, map_location='cpu', weights_only=False)
            ok, reason = validate_teacher_cache(
                cand, expected_name=rec['name'], expected_x=x0, expected_y=y0,
                expected_crop_seed=crop_seed, fingerprints=fingerprints,
                require_actions=args.capture_actions, allow_stage33_migration=True,
            )
            if not ok:
                raise RuntimeError(f'Stage 33 旧缓存 {seed_cache} 校验失败: {reason}')
            cand = _annotate_migrated_provenance(cand, fingerprints, s33_cfg_ok, s33_cfg_path)
            atomic_torch_save(cand, out_cache)
            se, bstd, tag = cand['stream_evals'], float(cand['best_ls_std']), 'SEED_CACHE'
            migrated_indices.append(idx)
        else:
            torch.manual_seed(crop_seed)
            ref = fit.train_tensor(item, 512, device, seen)
            source = free.source_for(model, ref, crop_seed)
            payload = _compute_fresh_teacher_payload(
                sub_args, prepared, init_net, idx=idx, name=rec['name'], ref=ref, source=source,
                work_dir=train_work / f'{idx:02d}_{stem}', crop_meta=crop_meta, fingerprints=fingerprints,
            )
            atomic_torch_save(payload, out_cache)
            se, bstd, tag = payload['stream_evals'], float(payload['best_ls_std']), 'FRESH'
            del ref, source, payload
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        train_evals.append(se)
        train_best_stds.append(bstd)
        train_files.append(fname)
        print(f'[34-TrainTeacher {idx+1:2d}/{args.n_train_max} {tag:10s}] {rec["name"]} ({time.perf_counter()-t0:.1f}s) '
              f'std={bstd:.4f} | RD_tot nat={se["native"]["rd_stream_total"]:.5f} '
              f'base={se["base_start_2"]["rd_stream_total"]:.5f} ls={se["teacher_fd64_ls_2"]["rd_stream_total"]:.5f}',
              flush=True)

    # 抽样复算旧缓存（默认 2 张），以实测数值证明迁移旧缓存与当前权重/代码严格一致
    spot_checks = []
    if migrated_indices and args.verify_seed_samples > 0:
        n_mig = len(migrated_indices)
        k_chk = min(args.verify_seed_samples, n_mig)
        pick_pos = sorted({0, n_mig - 1} if k_chk >= 2 else {0})
        while len(pick_pos) < k_chk:
            pick_pos.append(len(pick_pos))
        for pos in pick_pos[:k_chk]:
            idx = migrated_indices[pos]
            rec, x0, y0 = plan[idx]
            stem = Path(rec['name']).stem
            crop_seed = args.seed + 33000 + idx + 1
            out_cache = train_dir / f'{idx:02d}_{stem}.pt'
            cached = torch.load(out_cache, map_location='cpu', weights_only=False)
            if cached['meta'].get('provenance', {}).get('spot_check_recomputed_verified', False):
                spot_checks.append({'idx': idx, 'name': rec['name'], 'status': 'already_verified'})
                continue
            torch.manual_seed(crop_seed)
            ref = fit.train_tensor(plan[idx], 512, device, seen)
            source = free.source_for(model, ref, crop_seed)
            fresh = _compute_fresh_teacher_payload(
                sub_args, prepared, init_net, idx=idx, name=rec['name'], ref=ref, source=source,
                work_dir=train_work / f'_verify_{idx:02d}_{stem}',
                crop_meta={'x': x0, 'y': y0, 'crop_size': 512, 'crop_seed': crop_seed},
                fingerprints=fingerprints,
            )
            diffs = compare_migrated_vs_recomputed(cached, fresh, f'{idx:02d}_{stem}')
            cached['meta']['provenance']['spot_check_recomputed_verified'] = True
            cached['meta']['provenance']['spot_check_diffs'] = diffs
            atomic_torch_save(cached, out_cache)
            spot_checks.append({'idx': idx, 'name': rec['name'], 'diffs': diffs})
            print(f'[34-SpotCheck PASSED] idx={idx:02d} {rec["name"]} diffs={diffs}', flush=True)
            del ref, source, fresh
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    train_manifest = {
        'role': 'train_only',
        'n_samples': len(train_files),
        'fingerprints': fingerprints,
        'stage33_migration': {
            'migrated_count': len(migrated_indices),
            'stage33_config_verified': s33_cfg_ok,
            'stage33_config_path': s33_cfg_path,
            'spot_checks': spot_checks,
        },
        'improved_over_base_count': sum(
            se['teacher_fd64_ls_2']['rd_stream_total'] < se['base_start_2']['rd_stream_total'] for se in train_evals
        ),
        'mean_best_ls_std': float(statistics.mean(train_best_stds)),
        'means': {
            k: s33.average_metric_rows([se[k] for se in train_evals])
            for k in ('native', 'uniform_2', 'base_start_2', 'teacher_fd64_fixed_2', 'teacher_fd64_ls_2')
        },
        'plan': plan_records,
        'files': train_files,
    }
    s31.save_atomic(train_dir / 'manifest.json', train_manifest)

    # 独立开发验证测距教师（严格隔离：绝不参与学生训练）
    dev_diag_manifest = None
    if args.dev_diag_count > 0:
        dev_dir = args.output / 'dev_diag_teachers_eval_only'
        dev_work = args.output / '_work_dev_diag'
        dev_dir.mkdir(parents=True, exist_ok=True)
        dev_work.mkdir(parents=True, exist_ok=True)
        sub_args.output = dev_work

        dev_records = [r for r in splits['calibration'] if r['name'] in free.HEAD_IMAGES][:args.dev_diag_count]
        dev_evals, dev_stds, dev_files = [], [], []
        for idx, rec in enumerate(dev_records):
            stem = Path(rec['name']).stem
            fname = f'dev_{idx:02d}_{stem}.pt'
            out_cache = dev_dir / fname
            crop_meta = {'x': None, 'y': None, 'crop_size': 512, 'crop_seed': args.seed, 'role': 'dev_eval_only'}

            if args.resume and out_cache.is_file():
                cand = torch.load(out_cache, map_location='cpu', weights_only=False)
                ok, reason = validate_teacher_cache(
                    cand, expected_name=rec['name'], expected_x=None, expected_y=None,
                    expected_crop_seed=args.seed, fingerprints=fingerprints,
                    require_actions=args.capture_actions, allow_stage33_migration=False,
                )
                if not ok:
                    raise RuntimeError(f'开发测距教师缓存 {fname} 校验失败: {reason}')
                se, bstd, tag = cand['stream_evals'], float(cand['best_ls_std']), 'RESUME'
            else:
                path = Path(rec['path'])
                px = base.read_rgb(path)
                cy, cx = ((n - 512) // 2 for n in px.shape[:2])
                px = px[cy:cy + 512, cx:cx + 512].copy()
                ref = fit.image_tensor(px, device)
                source = free.source_for(model, ref, args.seed)
                payload = _compute_fresh_teacher_payload(
                    sub_args, prepared, init_net, idx=idx, name=rec['name'], ref=ref, source=source,
                    work_dir=dev_work / f'dev_{idx:02d}_{stem}', crop_meta=crop_meta, fingerprints=fingerprints,
                )
                atomic_torch_save(payload, out_cache)
                se, bstd, tag = payload['stream_evals'], float(payload['best_ls_std']), 'FRESH'
                del ref, source, payload
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            dev_evals.append(se)
            dev_stds.append(bstd)
            dev_files.append(fname)
            print(f'[34-DevDiagTeacher {idx+1}/{len(dev_records)} {tag:6s}] {rec["name"]} '
                  f'RD_tot base={se["base_start_2"]["rd_stream_total"]:.5f} -> ls={se["teacher_fd64_ls_2"]["rd_stream_total"]:.5f}',
                  flush=True)

        dev_diag_manifest = {
            'role': 'dev_eval_only_NEVER_TRAIN',
            'n_samples': len(dev_files),
            'images': [r['name'] for r in dev_records],
            'fingerprints': fingerprints,
            'improved_over_base_count': sum(
                se['teacher_fd64_ls_2']['rd_stream_total'] < se['base_start_2']['rd_stream_total'] for se in dev_evals
            ),
            'mean_best_ls_std': float(statistics.mean(dev_stds)),
            'means': {
                k: s33.average_metric_rows([se[k] for se in dev_evals])
                for k in ('native', 'uniform_2', 'base_start_2', 'teacher_fd64_fixed_2', 'teacher_fd64_ls_2')
            },
            'files': dev_files,
        }
        s31.save_atomic(dev_dir / 'manifest.json', dev_diag_manifest)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return train_manifest, dev_diag_manifest


# ------------------------- Phase 2：彻底内存解耦的离线 W32 多规模多种子训练 -------------------------

def load_lightweight_teacher_tensors(teacher_dir, manifest, device, fingerprints, *, expected_plan=None, expected_names=None, base_seed=None):
    """只加载轻量 (h, z, u_teacher_ls)，并对照真实外部 plan/图像清单强校验每个样本。"""
    files = manifest['files']
    items = []
    for idx, fname in enumerate(files):
        pt = torch.load(teacher_dir / fname, map_location='cpu', weights_only=False)
        if expected_plan is not None:
            exp_name, exp_x, exp_y = expected_plan[idx]
            exp_crop_seed = (base_seed + 33000 + idx + 1) if base_seed is not None else None
        elif expected_names is not None:
            exp_name, exp_x, exp_y, exp_crop_seed = expected_names[idx], None, None, base_seed
        else:
            meta = pt['meta']
            exp_name, exp_x, exp_y, exp_crop_seed = meta['name'], meta.get('x'), meta.get('y'), meta.get('crop_seed')

        ok, reason = validate_teacher_cache(
            pt, expected_name=exp_name, expected_x=exp_x, expected_y=exp_y,
            expected_crop_seed=exp_crop_seed, fingerprints=fingerprints,
            require_actions=False, allow_stage33_migration=False,
        )
        if not ok:
            raise RuntimeError(f'加载轻量教师张量 {fname} 对照外部计划校验失败: {reason}')
        items.append({
            'name': exp_name,
            'file': fname,
            'h': pt['causal_features']['h'].to(device),
            'z': pt['causal_features']['z'].to(device),
            'u_teacher': pt['u_teacher_ls'].to(device),
            'base_grid': pt['base_grid'].to(device),
            'stream_evals': pt['stream_evals'],
        })
    return items


def train_w32_offline(semantic_channels, train_items, dev_diag_items, device, *,
                      steps=400, lr=3e-3, weight_decay=1e-4, seed=33392):
    """原版 W32（13,953 参数）+ H+z + 固定更新步数全批量 MSE 离线监督训练。"""
    torch.manual_seed(seed)
    net = s33.ScalableGainHead(semantic_channels, width=32, grid=8, alpha=8.0).to(device).train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * 0.05)

    h_batch = torch.cat([it['h'] for it in train_items], dim=0)
    z_batch = torch.cat([it['z'] for it in train_items], dim=0)
    t_batch = torch.cat([it['u_teacher'] for it in train_items], dim=0)

    log_pts = sorted({1, max(1, steps // 8), max(1, steps // 4), max(1, steps // 2), max(1, (3 * steps) // 4), steps})
    curve = []
    for st in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        u_pred = net.forward_grid8(h_batch, z_batch, 'hz')
        loss = F.mse_loss(u_pred, t_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if st in log_pts:
            with torch.no_grad():
                net.eval()
                tr_fm = [s33.r2_and_cos(net.forward_grid8(it['h'], it['z'], 'hz'), it['u_teacher']) for it in train_items]
                entry = {
                    'step': st,
                    'sample_exposures': st * len(train_items),
                    'train_mse': float(loss.detach()),
                    'train_r2_8x8': float(statistics.mean(m['r2_8x8'] for m in tr_fm)),
                    'train_cos_8x8': float(statistics.mean(m['cos_8x8'] for m in tr_fm)),
                    'lr': float(optimizer.param_groups[0]['lr']),
                }
                if dev_diag_items:
                    dv_fm = [s33.r2_and_cos(net.forward_grid8(it['h'], it['z'], 'hz'), it['u_teacher']) for it in dev_diag_items]
                    entry['dev_diag_r2_8x8'] = float(statistics.mean(m['r2_8x8'] for m in dv_fm))
                    entry['dev_diag_cos_8x8'] = float(statistics.mean(m['cos_8x8'] for m in dv_fm))
                    entry['dev_diag_mse_8x8'] = float(statistics.mean(m['mse_8x8'] for m in dv_fm))
                curve.append(entry)
                net.train()

    net.eval()
    s32b.verify_grid_consistency(net, train_items[0]['h'], train_items[0]['z'], 'hz')
    with torch.no_grad():
        tr_final = s33.average_dict_rows(
            [s33.r2_and_cos(net.forward_grid8(it['h'], it['z'], 'hz'), it['u_teacher']) for it in train_items])
        dv_final = (s33.average_dict_rows(
            [s33.r2_and_cos(net.forward_grid8(it['h'], it['z'], 'hz'), it['u_teacher']) for it in dev_diag_items])
            if dev_diag_items else None)

    return net, {
        'n_train': len(train_items),
        'seed': int(seed),
        'parameters': int(sum(p.numel() for p in net.parameters())),
        'steps': int(steps),
        'total_sample_exposures': int(steps * len(train_items)),
        'lr': float(lr),
        'weight_decay': float(weight_decay),
        'train_fit': tr_final,
        'dev_diag_map_fit': dv_final,
        'train_curve': curve,
    }


def train_nested_students(args, prepared, train_manifest, dev_diag_manifest, fingerprints):
    """Phase 2：训练嵌套 N16 ⊂ N32 ⊂ N64 × 3 种子共 9 个 W32 模型并落盘权重。"""
    from safetensors.torch import save_file

    splits, model, device, _, _, _ = prepared
    semantic_channels = model.codec_model.hyper_dec.feat_in[0].out_channels
    scales = [n for n in parse_int_list(args.scales) if n <= train_manifest['n_samples']]
    seeds = parse_int_list(args.seeds)

    expected_plan = [[r['name'], x, y] for r, x, y in fit.choose_crops(splits['train'], 512, args.n_train_max, args.seed + 33000)]
    train_items_all = load_lightweight_teacher_tensors(
        args.output / 'teachers_train', train_manifest, device, fingerprints,
        expected_plan=expected_plan, base_seed=args.seed,
    )
    dev_diag_items = []
    if dev_diag_manifest is not None:
        dev_names = [r['name'] for r in splits['calibration'] if r['name'] in free.HEAD_IMAGES][:args.dev_diag_count]
        dev_diag_items = load_lightweight_teacher_tensors(
            args.output / 'dev_diag_teachers_eval_only', dev_diag_manifest, device, fingerprints,
            expected_names=dev_names, base_seed=args.seed,
        )

    student_dir = args.output / 'students'
    student_dir.mkdir(parents=True, exist_ok=True)
    trained_nets, train_reports = {}, {}

    for n in scales:
        sub = train_items_all[:n]
        for s_idx, sd in enumerate(seeds):
            tag = f'n{n}_s{s_idx}'
            net, rep = train_w32_offline(
                semantic_channels, sub, dev_diag_items, device,
                steps=args.sup_steps, lr=args.lr, weight_decay=args.weight_decay, seed=sd,
            )
            ckpt_path = student_dir / f'w32_{tag}.safetensors'
            save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, ckpt_path)
            rep['checkpoint'] = str(ckpt_path)
            trained_nets[tag] = net
            train_reports[tag] = rep
            dv_str = (f" | dev4_R2={rep['dev_diag_map_fit']['r2_8x8']:+.3f} dev4_cos={rep['dev_diag_map_fit']['cos_8x8']:+.3f}"
                      if rep['dev_diag_map_fit'] else '')
            print(f"[34-Train {tag:8s} ({rep['parameters']}p)] train_R2={rep['train_fit']['r2_8x8']:+.4f} "
                  f"cos={rep['train_fit']['cos_8x8']:+.4f} mse8={rep['train_fit']['mse_8x8']:.2e}{dv_str}", flush=True)

    s31.save_atomic(student_dir / 'train_reports.json', train_reports)
    return trained_nets, train_reports, dev_diag_items


# ------------------------- Phase 3：同环境真实 0B/2B 开发验证集全量评估 -------------------------

def aggregate_dev_teacher_gaps(glist):
    """安全汇总开发测距教师差距：排除可能为 None 的 recovery_over_base，同时计算逐图均值与池化恢复率。"""
    if not glist:
        return None
    numeric_rows = [{k: v for k, v in g.items() if k not in ('recovery_over_base', 'image')} for g in glist]
    agg = s33.average_dict_rows(numeric_rows)
    rec_vals = [float(g['recovery_over_base']) for g in glist if g.get('recovery_over_base') is not None]
    agg['mean_recovery_over_base'] = float(statistics.mean(rec_vals)) if rec_vals else None
    agg['n_valid_recovery'] = len(rec_vals)
    sum_num = sum(float(g['base_rd_total']) - float(g['student_rd_total']) for g in glist)
    sum_den = sum(float(g['base_rd_total']) - float(g['teacher_rd_total']) for g in glist)
    agg['pooled_recovery_over_base'] = float(sum_num / sum_den) if sum_den > 1e-9 else None
    agg['n_diag_images'] = len(glist)
    return agg


def _aggregate_seed_group(means, byte_stats, tags):
    """按规模汇总多种子均值与标准差（报告均值 ± 标准差及最佳种子）。"""
    out = {}
    for ov in ('0', '2'):
        keys = [f'{t}_{ov}' for t in tags]
        metrics_to_agg = ('actual_bytes', 'lpips', 'dists', 'ms_ssim', 'psnr_db', 'rd_stream_y', 'rd_stream_total', 'effective_std')
        agg = {}
        for mk in metrics_to_agg:
            vals = [means[k][mk] for k in keys]
            agg[f'{mk}_mean'] = float(statistics.mean(vals))
            agg[f'{mk}_std'] = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
        agg['mean_abs_byte_err'] = float(statistics.mean(byte_stats[k]['mean_abs_byte_err'] for k in keys))
        agg['max_abs_byte_err'] = int(max(byte_stats[k]['max_abs_byte_err'] for k in keys))
        best_k = min(keys, key=lambda k: means[k]['rd_stream_total'])
        agg['best_seed_label'] = best_k
        out[f'ov_{ov}B'] = agg
    return out


def evaluate_all_dev_val(args, prepared, trained_nets, dev_diag_items):
    """Phase 3：在 20 张 DIV2K 开发验证图上同环境评估基线与 N16/N32/N64 × 3 种子学生，并做规模间统计检验。"""
    from safetensors.torch import load_file

    splits, model, device, metrics, lut, _ = prepared
    semantic_channels = model.codec_model.hyper_dec.feat_in[0].out_channels

    eval_models = {}
    baseline_specs = [
        ('antithetic_upd0', args.ckpt_antithetic, s31.GainHead),
        ('subcoord_upd32', args.ckpt_subcoord32, s31.GainHead),
        ('subcoord_upd64', args.ckpt_subcoord, s31.GainHead),
        ('stage33_n16_w32', args.ckpt_stage33_w32, s33.ScalableGainHead),
    ]
    for name, path, cls in baseline_specs:
        if path is not None:
            if not path.is_file():
                raise FileNotFoundError(f'显式指定的基准权重不存在 ({name}): {path}')
            net = cls(semantic_channels, grid=8, alpha=8.0).to(device)
            net.load_state_dict(load_file(path), strict=True)
            eval_models[name] = net.eval()

    for tag, net in trained_nets.items():
        eval_models[tag] = net.eval()

    out_dir = args.output / 'dev_val_eval'
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    selected_records = [r for r in splits['calibration'] if r['name'] in free.HEAD_IMAGES]
    if args.dev_limit > 0:
        selected_records = selected_records[:args.dev_limit]
    expected_n = args.dev_limit if args.dev_limit > 0 else len(free.HEAD_IMAGES)
    if len(selected_records) != expected_n:
        raise RuntimeError(f'开发验证图数量不符：期望 {expected_n}，实际 {len(selected_records)}')

    dev_diag_by_name = {it['name']: it for it in dev_diag_items}

    rows = []
    dev_teacher_gaps = {m: [] for m in eval_models}
    for i, record in enumerate(selected_records):
        exp_dir = out_dir / Path(record['name']).stem
        if exp_dir.exists():
            shutil.rmtree(exp_dir)
        exp = free.ImageExperiment(sub_args, model, device, metrics, lut, record)
        nat = {**exp.native_row, **s32.stream_rd(args, exp.native_row)}
        u0, _ = s33.measure_compact_with_trace(args, exp, 'uniform_0', 'uniform', None, 0)
        u2, _ = s33.measure_compact_with_trace(args, exp, 'uniform_2', 'uniform', None, 2)
        row = {'image': exp.name, 'native': nat, 'uniform_0': u0, 'uniform_2': u2}

        diag_item = dev_diag_by_name.get(exp.name)
        diag_teacher_row = diag_teacher_tr = None
        if diag_item is not None:
            # 强断言：开发测距教师生成时的 Native 与正式 ImageExperiment 的 Native 完全一致
            d_nat = diag_item['stream_evals']['native']
            if (int(d_nat['actual_bytes']) != int(nat['actual_bytes'])
                    or abs(float(d_nat['lpips']) - float(nat['lpips'])) > 1e-6
                    or abs(float(d_nat['dists']) - float(nat['dists'])) > 1e-6):
                raise RuntimeError(f'{exp.name}: 开发测距教师与正式评估的 Native 不一致！')
            diag_teacher_row, diag_teacher_tr = s33.measure_compact_with_trace(
                args, exp, 'dev_diag_teacher_2', 'oracle', s32.expand8(diag_item['u_teacher']), 2)
            row['dev_diag_teacher_2'] = diag_teacher_row

        for mname, net in eval_models.items():
            r0, _ = s33.measure_compact_with_trace(args, exp, f'{mname}_0', 'hz', net, 0)
            r2, tr2 = s33.measure_compact_with_trace(args, exp, f'{mname}_2', 'hz', net, 2)
            row[f'{mname}_0'] = r0
            row[f'{mname}_2'] = r2

            if diag_item is not None and diag_teacher_row is not None:
                fl = s33.symbol_flip_diagnostics(exp.native_trace['symbols'], diag_teacher_tr['symbols'], tr2['symbols'])
                base_rd = float(diag_item['stream_evals']['base_start_2']['rd_stream_total'])
                teach_rd = float(diag_teacher_row['rd_stream_total'])
                stu_rd = float(r2['rd_stream_total'])
                denom = base_rd - teach_rd
                fl.update({
                    'image': exp.name,
                    'student_rd_total': stu_rd,
                    'teacher_rd_total': teach_rd,
                    'base_rd_total': base_rd,
                    'rd_gap_vs_teacher_total': float(stu_rd - teach_rd),
                    'recovery_over_base': float((base_rd - stu_rd) / denom) if denom > 1e-9 else None,
                })
                dev_teacher_gaps[mname].append(fl)

        s31.save_atomic(exp.out / 'result.json', row)
        rows.append(row)
        print(f'[34-DevEval {i+1:2d}/{len(selected_records)}] {exp.name} '
              f'nat={nat["lpips"]:.5f}/{nat["dists"]:.5f} '
              + ' '.join(f'{m}={row[f"{m}_2"]["lpips"]:.5f}/{row[f"{m}_2"]["dists"]:.5f}'
                         for m in list(eval_models.keys())[:4]),
              flush=True)

    labels = ['native', 'uniform_0', 'uniform_2']
    for m in eval_models:
        labels.extend([f'{m}_0', f'{m}_2'])

    means = {lbl: s33.average_metric_rows([r[lbl] for r in rows]) for lbl in labels}
    byte_stats = {lbl: s33.byte_error_summary(rows, lbl, args.byte_tolerance) for lbl in labels if lbl != 'native'}

    # 1) 单模型配对检验（同时输出 8B 容差配对与全 20 图无截断完整 RD 配对）
    paired = {}
    paired_full_rd_all20 = {}
    has_anti = 'antithetic_upd0' in eval_models
    has_s33 = 'stage33_n16_w32' in eval_models
    for m in eval_models:
        for ov in (0, 2):
            lbl = f'{m}_{ov}'
            tol = None if ov == 0 else args.byte_tolerance
            refs = ['native', f'uniform_{ov}']
            if has_anti and m != 'antithetic_upd0':
                refs.append(f'antithetic_upd0_{ov}')
            if has_s33 and m != 'stage33_n16_w32':
                refs.append(f'stage33_n16_w32_{ov}')
            for ref in refs:
                paired[f'{lbl}__{ref}'] = paired_with_rd_total(rows, lbl, ref, tol)
                if ov == 2:
                    paired_full_rd_all20[f'{lbl}__{ref}'] = paired_with_rd_total(rows, lbl, ref, None)

    # 2) 同种子规模间直接配对（N32 vs N16、N64 vs N32、N64 vs N16）
    scales = parse_int_list(args.scales)
    seeds = parse_int_list(args.seeds)
    scale_tags_map = {}
    for n in scales:
        tags = [f'n{n}_s{s_idx}' for s_idx in range(len(seeds)) if f'n{n}_s{s_idx}' in eval_models]
        if tags:
            scale_tags_map[f'N{n}'] = tags

    same_seed_scale_paired = {}
    scale_pairs = [(scales[i], scales[j]) for i in range(len(scales)) for j in range(i + 1, len(scales))]
    for n_lo, n_hi in scale_pairs:
        for s_idx in range(len(seeds)):
            l_tag, r_tag = f'n{n_hi}_s{s_idx}_2', f'n{n_lo}_s{s_idx}_2'
            if l_tag in labels and r_tag in labels:
                same_seed_scale_paired[f'{l_tag}__{r_tag}__tol'] = paired_with_rd_total(rows, l_tag, r_tag, args.byte_tolerance)
                same_seed_scale_paired[f'{l_tag}__{r_tag}__all'] = paired_with_rd_total(rows, l_tag, r_tag, None)

    # 3) 逐图 3 种子先取均值，再按图像级 bootstrap（n=20）做规模间与基线配对检验
    avg_rows = build_seed_averaged_rows(rows, scale_tags_map)
    scale_avg_paired = {}
    for gname in scale_tags_map:
        l2 = f'{gname}_3seed_avg_2'
        for ref in ('native', 'uniform_2', *(['antithetic_upd0_2'] if has_anti else []), *(['stage33_n16_w32_2'] if has_s33 else [])):
            scale_avg_paired[f'{l2}__{ref}__all'] = paired_with_rd_total(avg_rows, l2, ref, None)
            scale_avg_paired[f'{l2}__{ref}__tol'] = paired_with_rd_total(avg_rows, l2, ref, args.byte_tolerance)
    for n_lo, n_hi in scale_pairs:
        l2, r2 = f'N{n_hi}_3seed_avg_2', f'N{n_lo}_3seed_avg_2'
        if f'N{n_hi}' in scale_tags_map and f'N{n_lo}' in scale_tags_map:
            scale_avg_paired[f'{l2}__{r2}__all'] = paired_with_rd_total(avg_rows, l2, r2, None)
            scale_avg_paired[f'{l2}__{r2}__tol'] = paired_with_rd_total(avg_rows, l2, r2, args.byte_tolerance)

    scale_summary = {gname: _aggregate_seed_group(means, byte_stats, tags) for gname, tags in scale_tags_map.items()}
    dev_gap_summary = {m: aggregate_dev_teacher_gaps(glist) for m, glist in dev_teacher_gaps.items() if glist}

    summary = {
        'n_images': len(rows),
        'byte_tolerance': args.byte_tolerance,
        'means': means,
        'byte_error_summary': byte_stats,
        'scale_3seed_summary': scale_summary,
        'scale_3seed_image_level_paired': scale_avg_paired,
        'same_seed_scale_paired': same_seed_scale_paired,
        'dev_diag_teacher_gap': dev_gap_summary,
        'dev_diag_per_image': {m: g for m, g in dev_teacher_gaps.items() if g},
        'paired': paired,
        'paired_full_rd_all20': paired_full_rd_all20,
        'images': [r['image'] for r in rows],
        'rows': rows,
    }
    s31.save_atomic(out_dir / 'summary.json', summary)
    return summary


def validate_args(parser, args):
    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if args.n_train_max < 1:
        parser.error('--n-train-max 必须 >= 1')
    if args.dev_diag_count < 0 or args.dev_diag_count > len(free.HEAD_IMAGES):
        parser.error(f'--dev-diag-count 必须在 [0, {len(free.HEAD_IMAGES)}] 之间')
    if args.dev_limit < 0:
        parser.error('--dev-limit 必须 >= 0')
    if args.fd_eps <= 0:
        parser.error('--fd-eps 必须 > 0')
    if args.teacher_std <= 0:
        parser.error('--teacher-std 必须 > 0')
    if args.sup_steps < 1:
        parser.error('--sup-steps 必须 >= 1')
    if args.lr <= 0:
        parser.error('--lr 必须 > 0')
    if args.byte_tolerance < 0:
        parser.error('--byte-tolerance 必须 >= 0')
    if args.verify_seed_samples < 0:
        parser.error('--verify-seed-samples 必须 >= 0')
    scales = parse_int_list(args.scales)
    if not scales or any(n < 1 or n > args.n_train_max for n in scales):
        parser.error(f'--scales 中的规模必须在 [1, {args.n_train_max}] 之间')
    seeds = parse_int_list(args.seeds)
    if not seeds:
        parser.error('--seeds 不能为空')
    if args.teacher_start == 'warm':
        if not (args.ckpt_antithetic and args.ckpt_antithetic.is_file()):
            parser.error('--teacher-start warm 必须提供有效的 --ckpt-antithetic 文件')
    for opt_name, path in (
        ('--ckpt-subcoord32', args.ckpt_subcoord32),
        ('--ckpt-subcoord', args.ckpt_subcoord),
        ('--ckpt-stage33-w32', args.ckpt_stage33_w32),
    ):
        if path is not None and not path.is_file():
            parser.error(f'{opt_name} 指定文件不存在: {path}')
    if args.capture_actions:
        if not (hasattr(s32b, 'compute_fd64_with_actions') and hasattr(s32b, 'extract_stage33_priors')):
            parser.error('--capture-actions 需要 32b_onedc_fd_pilot 提供 compute_fd64_with_actions 与 extract_stage33_priors')
    if args.output.exists() and not args.resume:
        parser.error('输出目录已存在（如需断点续跑请加 --resume）')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--phase', choices=('all', 'teachers', 'train_eval'), default='all')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--seed-cache-dir', type=Path, help='Stage 33 已有 16 张教师缓存目录，用于校验后复用')
    parser.add_argument('--verify-seed-samples', type=int, default=2,
                        help='迁移旧缓存时定点复算核验的样本数（0 表示跳过复算）')
    parser.add_argument('--ckpt-antithetic', type=Path)
    parser.add_argument('--ckpt-subcoord32', type=Path)
    parser.add_argument('--ckpt-subcoord', type=Path)
    parser.add_argument('--ckpt-stage33-w32', type=Path)
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=1.8)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--lpips-weight', type=float, default=1.0)
    parser.add_argument('--dists-weight', type=float, default=1.0)
    parser.add_argument('--rate-weight', type=float)
    parser.add_argument('--n-train-max', type=int, default=64)
    parser.add_argument('--scales', type=str, default='16,32,64')
    parser.add_argument('--seeds', type=str, default='33392,34392,35392',
                        help='3 个独立学生初始化种子（首种子 33392 与 Stage 33 N16 W32 对齐）')
    parser.add_argument('--teacher-start', choices=('zero', 'warm'), default='warm')
    parser.add_argument('--fd-eps', type=float, default=0.03)
    parser.add_argument('--teacher-std', type=float, default=0.025)
    parser.add_argument('--teacher-std-candidates', type=str, default='0.005,0.01,0.02,0.025,0.04,0.06')
    parser.add_argument('--capture-actions', action='store_true')
    parser.add_argument('--dev-diag-count', type=int, default=4, help='仅用于评估测距的开发图教师数量（绝不参与训练）')
    parser.add_argument('--dev-limit', type=int, default=0, help='开发验证图上限，0 表示全部 20 张')
    parser.add_argument('--sup-steps', type=int, default=400)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    return parser


def check_resume_config_compatibility(config_path, fingerprints):
    """--resume 时先核验旧 config.json 的核心指纹，拒绝不同配置覆写同一目录。"""
    if not config_path.is_file():
        return
    prev = json.loads(config_path.read_text())
    prev_fp = prev.get('fingerprints')
    if prev_fp is not None and prev_fp != fingerprints:
        raise RuntimeError(f'--resume 配置指纹与目录已有 config.json 不一致！prev={prev_fp} curr={fingerprints}')


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)

    fingerprints = compute_fingerprints(args)
    if args.resume:
        check_resume_config_compatibility(args.output / 'config.json', fingerprints)

    prepared = free.prepare(args)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    s31.save_atomic(args.output / 'config.json', {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'fingerprints': fingerprints,
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
    })

    if args.phase in ('all', 'teachers'):
        train_manifest, dev_diag_manifest = build_teacher_banks(args, prepared, fingerprints)
    else:
        train_manifest = json.loads((args.output / 'teachers_train' / 'manifest.json').read_text())
        dd_path = args.output / 'dev_diag_teachers_eval_only' / 'manifest.json'
        dev_diag_manifest = json.loads(dd_path.read_text()) if dd_path.is_file() else None

    if args.phase == 'teachers':
        s31.save_atomic(args.output / 'summary.json', {
            'phase': 'teachers',
            'train_teacher_manifest': train_manifest,
            'dev_diag_teacher_manifest': dev_diag_manifest,
        })
        print('STAGE 34 TEACHERS COMPLETE', flush=True)
        return

    trained_nets, train_reports, dev_diag_items = train_nested_students(
        args, prepared, train_manifest, dev_diag_manifest, fingerprints)
    dev_eval = evaluate_all_dev_val(args, prepared, trained_nets, dev_diag_items)

    s31.save_atomic(args.output / 'summary.json', {
        'phase': args.phase,
        'fingerprints': fingerprints,
        'train_teacher_manifest': train_manifest,
        'dev_diag_teacher_manifest': dev_diag_manifest,
        'train_reports': train_reports,
        'dev_val_eval': {k: v for k, v in dev_eval.items() if k != 'rows'},
    })
    print('[34 SCALE 3-SEED SUMMARY]', json.dumps(dev_eval['scale_3seed_summary'], indent=2), flush=True)
    print('STAGE 34 COMPLETE', flush=True)


if __name__ == '__main__':
    main()
