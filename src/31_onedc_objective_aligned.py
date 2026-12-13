#!/usr/bin/env python3
"""第 31 阶段：训练目标与真实编码目标对齐（真实离散 STE 码率 + 1:1 感知平衡 + 对偶真实残差消噪 STE）。

保持网络结构极简不变（8×8 FreeHeadV2，13,953 参数，冻结 OneDC，无 Adapter），仅修复训练目标的 3 项核心偏差：
1. 真实离散可微码率（STE_yq）：用未 detach 的 STE 整数残差 y_q 替代均匀噪声 add_noise(y_res) 计算
   get_y_gaussian_bits(y_q, scales/delta)——消除 2.85 倍虚高码率与 80%+ 全零平坦区的虚假码率梯度，且全区间梯度符号严格正确。
2. 平衡感知权重：默认 lpips_weight=1.0, dists_weight=1.0，防止 LPIPS 提升以牺牲 DISTS 为代价。
3. 对偶真实残差 STE（--distortion-mode antithetic）：对同一张图用真实量化误差 e_q = round(r/Δ) - r/Δ 的
   +e_q 与 -e_q 两次前向取平均 0.5*(D_+ + D_-)，100% 保持分布内误差幅度且精确抵消一阶零均值 STE 噪声梯度。

评估协议严格采用真实落盘的 0B（固定 s=0）与 2B（紧凑 scale_q8）码流并校验比特级回环一致。
"""

import argparse
from contextlib import contextmanager
import importlib.util
import json
import math
from pathlib import Path
import statistics
import struct
import tempfile
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F


spec = importlib.util.spec_from_file_location('heads27', Path(__file__).with_name('27_onedc_free_heads_v2.py'))
if spec is None or spec.loader is None:
    raise ImportError('缺少第 27 阶段脚本 27_onedc_free_heads_v2.py')
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
free, fit, base, rate, spatial = v2.free, v2.fit, v2.base, v2.free.rate, v2.free.spatial

ARMS = ('hz', 'h_shuffled_z', 'h', 'z')
SCALE_HDR = struct.Struct('>h')
METRICS = ('actual_bytes', 'bpp', 'y_bytes', 'z_bytes', 'header_bytes', 'lpips', 'dists', 'ms_ssim', 'psnr_db')


def save_atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', delete=False) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')
    Path(f.name).replace(path)


class GainHead(nn.Module):
    """在 8×8 FreeHeadV2 外部乘固定增益 alpha（默认 8.0），零初始化下仍严格等于 0。"""

    def __init__(self, semantic_channels, grid=8, alpha=8.0, clamp_val=0.5):
        super().__init__()
        self.head = v2.FreeHeadV2(semantic_channels, grid=grid)
        self.alpha = float(alpha)
        self.clamp_val = float(clamp_val)
        self.last_stats = {'raw_std': 0.0, 'offset_std': 0.0, 'bf16_active_frac': 0.0}

    def forward(self, h, z, mode):
        raw = self.head(h, z, mode)
        out = free.centered((self.alpha * raw).clamp(-self.clamp_val, self.clamp_val))
        with torch.no_grad():
            bf16_d = torch.exp2(out.float()).to(torch.bfloat16)
            self.last_stats = {
                'raw_std': float(raw.std(unbiased=False)),
                'offset_std': float(out.std(unbiased=False)),
                'offset_max_abs': float(out.abs().max()),
                'bf16_active_frac': float((bf16_d != 1.0).float().mean()),
            }
        return out


@contextmanager
def patch_codec_quant_and_rate(codec, error_sign=1.0, real_ste_rate=True):
    """控制四分块量化误差符号（+1 为原版 STE，-1 为对偶真实残差）与真实离散 STE 码率。"""
    def signed_ste_quant(x):
        e_q = (torch.round(x) - x).detach()
        return x + error_sign * e_q

    def ste_rate_input(y_res):
        # 用未 detach 的 STE 整数残差替代均匀噪声，既对齐真实离散比特数又保持正确单调梯度。
        return y_res + (torch.round(y_res) - y_res).detach()

    if real_ste_rate:
        with patch.object(codec, 'quant', side_effect=signed_ste_quant), \
             patch.object(codec, 'add_noise', side_effect=ste_rate_input):
            yield
    else:
        with patch.object(codec, 'quant', side_effect=signed_ste_quant):
            yield


def forward_one_pass(model, metrics, lut, ref, source, mode, control, error_sign, real_ste_rate):
    latent, analysis = source
    codec = model.codec_model
    t = torch.full((1,), model.conditioning_timestep, dtype=torch.long, device=ref.device)
    allocation = free.Allocation(codec, lut, mode, control)
    with patch.object(codec, 'training', True), \
         patch.object(codec.enc, 'forward', return_value=analysis), \
         patch_codec_quant_and_rate(codec, error_sign=error_sign, real_ste_rate=real_ste_rate), \
         allocation.attach(), model.network_context_manager:
        x0, enc = model.forward_codec_unet(ref, latent, t, None)
    rgb = free.rgb01(model.vae_decode_image(x0.float()))
    target = free.rgb01(ref)
    pixel = F.l1_loss(rgb, target)
    lpips = metrics['lpips'](rgb, target).mean()
    dists = metrics['dists'](rgb, target).mean()
    return pixel, lpips, dists, enc, allocation


def objective_aligned(args, model, metrics, lut, ref, source, mode, control, diagnostic=False):
    real_rate = (args.rate_mode == 'ste_real')
    pix_p, lp_p, di_p, enc_p, alloc_p = forward_one_pass(
        model, metrics, lut, ref, source, mode, control, error_sign=1.0, real_ste_rate=real_rate)

    if args.distortion_mode == 'antithetic':
        pix_m, lp_m, di_m, _enc_m, _alloc_m = forward_one_pass(
            model, metrics, lut, ref, source, mode, control, error_sign=-1.0, real_ste_rate=real_rate)
        pixel = 0.5 * (pix_p + pix_m)
        lpips = 0.5 * (lp_p + lp_m)
        dists = 0.5 * (di_p + di_m)
    else:
        pixel, lpips, dists = pix_p, lp_p, di_p

    perceptual = args.lpips_weight * lpips + args.dists_weight * dists
    rate_term = enc_p['bpp_y']
    loss = args.pix_weight * pixel + perceptual + args.rate_weight * rate_term

    row = {
        'loss': float(loss.detach()),
        'pixel': float(pixel.detach()),
        'lpips_alex': float(lpips.detach()),
        'dists': float(dists.detach()),
        'rate_train_y': float(rate_term.detach()),
        'rate_hard_y': float(enc_p['bpp_hard_y'].detach()),
        'std_log2_step': float(alloc_p.offset.detach().std(unbiased=False)),
        **control.last_stats,
    }
    if diagnostic:
        params = list(control.parameters())

        def gnorm(term):
            vals = torch.autograd.grad(term, params, retain_graph=True)
            return float(torch.cat([v.float().flatten() for v in vals]).norm())

        row['perceptual_norm'] = gnorm(perceptual)
        row['weighted_rate_norm'] = gnorm(args.rate_weight * rate_term)
    if not all(math.isfinite(v) for v in row.values()):
        raise RuntimeError('损失或梯度出现非有限值')
    return loss, row


def pack_compact(scale, body, overhead):
    if overhead == 0:
        if scale != 0:
            raise ValueError('0B 协议全局尺度必须为 0')
        return body
    if overhead == 2:
        return SCALE_HDR.pack(scale) + body
    raise ValueError(f'仅支持 0B 或 2B 协议，收到 {overhead}')


def unpack_compact(data, overhead):
    if overhead == 0:
        return 0, data
    if overhead == 2:
        return SCALE_HDR.unpack_from(data)[0], data[2:]
    raise ValueError(overhead)


@torch.no_grad()
def measure_compact(exp, label, mode, head, overhead):
    def encode_fn(scale):
        oq, trace = exp.encode(mode, head, scale)
        return pack_compact(scale, oq[free.HEADER.size:], overhead), trace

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
    parsed_scale, body = unpack_compact(path.read_bytes(), overhead)
    if parsed_scale != scale:
        raise RuntimeError('紧凑头尺度回读不一致')
    alloc = free.Allocation(exp.codec, exp.lut, mode, head, parsed_scale)
    with alloc.attach():
        rgb = exp.model.decode(stream=body)
    rate.verify_trace(trace, alloc.prior.trace)
    row = exp.score(rgb, body, overhead)
    if path.stat().st_size != row['actual_bytes']:
        raise RuntimeError('落盘文件长度不符')
    if mode == 'uniform' and overhead == 0:
        if data != exp.native or not torch.equal(rgb, exp.native_rgb):
            raise RuntimeError('uniform 0B 未复现原版')
    delta = trace['delta'].float()
    ref_trace = trace if mode == 'uniform' else exp.encode('uniform', None, scale)[1]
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
    return row


def paired_full(rows, left, right, tolerance):
    res = free.paired(rows, left, right, math.inf if tolerance is None else tolerance)
    matched = [r for r in rows if r['image'] not in res['excluded']]
    if matched:
        for key in ('dists', 'actual_bytes'):
            res[f'relative_{key}_gain'] = float(1 - sum(r[left][key] for r in matched) / sum(r[right][key] for r in matched))
    return res


def eval_heads_compact(args, prepared, out_dir, heads):
    out_dir.mkdir(parents=True, exist_ok=True)
    run_args = argparse.Namespace(**vars(args))
    run_args.output = out_dir
    splits, model, device, metrics, lut, _ = prepared

    rows = []
    for record in splits['calibration']:
        if record['name'] not in free.HEAD_IMAGES:
            continue
        exp = free.ImageExperiment(run_args, model, device, metrics, lut, record)
        row = {'image': exp.name, 'native': exp.native_row}
        row['uniform_0'] = measure_compact(exp, 'uniform_0', 'uniform', None, 0)
        row['uniform_2'] = measure_compact(exp, 'uniform_2', 'uniform', None, 2)
        for mode, head in heads.items():
            row[f'{mode}_0'] = measure_compact(exp, f'{mode}_0', mode, head, 0)
            row[f'{mode}_2'] = measure_compact(exp, f'{mode}_2', mode, head, 2)
        save_atomic(exp.out / 'result.json', row)
        rows.append(row)
        print(f'[eval {out_dir.name}] {exp.name}', {k: round(row[k]['lpips'], 5) for k in ('native', 'uniform_2', 'hz_0', 'hz_2') if k in row}, flush=True)

    labels = ['native', 'uniform_0', 'uniform_2']
    for mode in heads:
        labels.extend([f'{mode}_0', f'{mode}_2'])
    means = {}
    for lbl in labels:
        keys = METRICS if lbl == 'native' else (*METRICS, 'effective_std', 'levels', 'active', 'symbol_change')
        means[lbl] = {k: float(statistics.mean(r[lbl][k] for r in rows)) for k in keys if k in rows[0][lbl]}

    paired = {}
    for mode in heads:
        for ov in (0, 2):
            lbl = f'{mode}_{ov}'
            tol = None if ov == 0 else args.byte_tolerance
            paired[f'{lbl}__native'] = paired_full(rows, lbl, 'native', tol)
            paired[f'{lbl}__uniform_{ov}'] = paired_full(rows, lbl, f'uniform_{ov}', tol)
    if 'hz' in heads:
        for ref_m in ('h', 'z', 'h_shuffled_z'):
            if ref_m in heads:
                for ov in (0, 2):
                    tol = None if ov == 0 else args.byte_tolerance
                    paired[f'hz_{ov}__{ref_m}_{ov}'] = paired_full(rows, f'hz_{ov}', f'{ref_m}_{ov}', tol)

    summary = {'means': means, 'paired': paired, 'images': [r['image'] for r in rows], 'rows': rows}
    save_atomic(out_dir / 'summary.json', summary)
    print(f'[SUMMARY {out_dir.name}]', json.dumps(means), flush=True)
    return summary


def main():
    from safetensors.torch import load_file, save_file

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest', 'oracle-dir', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=1.8)
    parser.add_argument('--head-grid', type=int, choices=(8, 32), default=8)
    parser.add_argument('--alpha', type=float, default=8.0)
    parser.add_argument('--rate-mode', choices=('ste_real', 'uniform_soft'), default='ste_real')
    parser.add_argument('--distortion-mode', choices=('ste', 'antithetic'), default='ste')
    parser.add_argument('--arms', type=str, default='hz,h_shuffled_z,h,z')
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--pix-weight', type=float, default=0.0)
    parser.add_argument('--lpips-weight', type=float, default=1.0)
    parser.add_argument('--dists-weight', type=float, default=1.0)
    parser.add_argument('--rate-weight', type=float)
    parser.add_argument('--crop-size', type=int, choices=(256, 512), default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--min-lr-ratio', type=float, default=0.1)
    parser.add_argument('--updates', type=int, default=400)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--log-every', type=int, default=100)
    args = parser.parse_args()

    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if args.output.exists():
        parser.error('输出目录已存在')
    oracle = json.loads((args.oracle_dir / 'summary.json').read_text())
    recipe = json.loads((args.oracle_dir / 'config.json').read_text())
    if (not oracle['continue_to_heads'] or recipe['checkpoint_lambda'] != args.checkpoint_lambda
            or recipe['manifest_sha256'] != base.sha256(args.manifest)):
        parser.error('必须由同一档位和划分通过 Oracle 筛选')

    selected_arms = tuple(a.strip() for a in args.arms.split(',') if a.strip())
    for a in selected_arms:
        if a not in ARMS:
            parser.error(f'未知实验组: {a}')

    prepared = free.prepare(args)
    splits, model, device, metrics, lut, weights = prepared
    args.output.mkdir(parents=True, exist_ok=False)
    save_atomic(args.output / 'config.json', {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'manifest_sha256': base.sha256(args.manifest),
        'weights': weights,
        'selected_arms': list(selected_arms),
        'device': torch.cuda.get_device_name(),
    })

    total_crops = args.updates * args.accumulation
    plan = fit.choose_crops(splits['train'], args.crop_size, total_crops, args.seed)
    save_atomic(args.output / 'plan.json', [[r['name'], x, y] for r, x, y in plan])
    seen = set()
    first = free.ImageExperiment(args, model, device, metrics, lut, splits['calibration'][0])
    semantic_channels = model.codec_model.hyper_dec.feat_in[0].out_channels

    heads = {}
    for mode in selected_arms:
        torch.manual_seed(args.seed)
        net = GainHead(semantic_channels, grid=args.head_grid, alpha=args.alpha).to(device)
        check = first.check_initial(mode, net)
        if check['proxy_std'] <= 0:
            raise RuntimeError('零初始化误关闭了熵输入')
        optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.updates), eta_min=args.lr * args.min_lr_ratio)
        history = []
        optimizer.zero_grad(set_to_none=True)
        for i, item in enumerate(plan):
            torch.manual_seed(args.seed + i + 1)
            ref = fit.train_tensor(item, args.crop_size, device, seen)
            source = free.source_for(model, ref, args.seed + i + 1)
            is_diag = (i % args.log_every == 0) or (i == total_crops - 1)
            loss, row = objective_aligned(args, model, metrics, lut, ref, source, mode, net, diagnostic=is_diag)
            row['lr'] = float(optimizer.param_groups[0]['lr'])
            (loss / args.accumulation).backward()
            if (i + 1) % args.accumulation == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            history.append(row)
            if is_diag:
                print(f'[{args.distortion_mode}/{args.rate_mode}] {mode} {i + 1}/{total_crops}', row, flush=True)
        ckpt = args.output / f'{mode}.safetensors'
        save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, ckpt)
        net.load_state_dict(load_file(ckpt), strict=True)
        heads[mode] = net.eval()
        save_atomic(args.output / f'{mode}.json', {
            'initial': check,
            'parameters': sum(p.numel() for p in net.parameters()),
            'sha256': base.sha256(ckpt),
            'history': history,
        })

    eval_heads_compact(args, prepared, args.output / 'eval_final', heads)
    print('STAGE 31 COMPLETE', flush=True)


if __name__ == '__main__':
    main()
