#!/usr/bin/env python3
"""固定 DiffEIC 码流和随机性，比较局部熵引导与空间对照。"""

import argparse
import hashlib
import json
import math
import sys
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def cdf_entropy(cdf, lengths):
    """对真实 rANS 整数 CDF 的有效区间计熵，尾部 escape 记为一个符号。"""
    rows = []
    for row, size in zip(cdf.to(torch.float64), lengths.reshape(-1).tolist()):
        valid = row[:size]
        width = valid.diff()
        if valid[0] != 0 or valid[-1] <= 0 or torch.any(width <= 0):
            raise ValueError('无效的 rANS CDF')
        p = width / valid[-1]
        rows.append(-(p * p.log2()).sum())
    return torch.stack(rows).to(torch.float32)


def decode_with_entropy(model, stream):
    from utils.ckbd import ckbd_anchor_unsequeeze, ckbd_nonanchor_unsequeeze

    codec = model.preprocess_model
    gaussian = codec.gaussian_conditional
    lut = cdf_entropy(gaussian.quantized_cdf.cpu(), gaussian.cdf_length.cpu())
    build_indexes = gaussian.build_indexes
    parts = []
    channels = []

    def record_indexes(scales):
        indexes = build_indexes(scales)
        # CUDA 上不申请统计张量，避免影响随后卷积的分配和算法选择。
        parts.append(indexes.detach().cpu())
        channels.append(indexes.shape[1])
        return indexes

    # 仅记录原解码器算出的索引，不修改符号、CDF 或解码顺序。
    with patch.object(gaussian, 'build_indexes', side_effect=record_indexes):
        hint = model.apply_condition_decompress(str(stream))
    expected_channels = list(codec.slice_ch)
    if channels != [width for width in expected_channels for _ in range(2)]:
        raise RuntimeError(f'解码切片序列与预期不符: {channels}')
    costs = [lut[indexes.long()].sum(dim=1, keepdim=True) for indexes in parts]
    entropy = torch.stack([
        ckbd_anchor_unsequeeze(costs[k]) + ckbd_nonanchor_unsequeeze(costs[k + 1])
        for k in range(0, len(costs), 2)
    ]).sum(dim=0).to(hint.device)
    target = (hint.shape[-2] // 2, hint.shape[-1] // 2)
    if entropy.shape[-2:] != target or not torch.isfinite(entropy).all():
        raise RuntimeError(f'局部熵图尺寸或取值有误: {tuple(entropy.shape)}')
    return hint, entropy


def spatial_maps(hint, entropy, seed):
    """构造同直方图的打乱控制和梯度控制，均在 /16 网格处理。"""
    flat = entropy.flatten()
    p10, p90 = torch.quantile(flat, flat.new_tensor([0.1, 0.9]))
    if not p90 > p10:
        raise ValueError('局部熵没有足够的空间变化')
    real = ((entropy - p10) / (p90 - p10)).clamp(0, 1)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    shuffled = real.flatten()[torch.randperm(real.numel(), generator=generator).to(real.device)].reshape_as(real)

    coarse = F.avg_pool2d(hint, 2)
    dx = F.pad(coarse.diff(dim=-1).abs(), (0, 1, 0, 0))
    dy = F.pad(coarse.diff(dim=-2).abs(), (0, 0, 0, 1))
    gradient = (dx + dy).mean(dim=1, keepdim=True)
    order = torch.argsort(gradient.flatten(), stable=True)
    texture = torch.empty_like(order, dtype=real.dtype)
    texture[order] = real.flatten().sort().values
    texture = texture.reshape_as(real)
    return {'uniform': real.mean().expand_as(real), 'shuffled': shuffled,
            'texture': texture, 'entropy': real}, (float(p10), float(p90))


def make_model(args):
    import pytorch_lightning as pl
    from omegaconf import OmegaConf

    sys.path.insert(0, str(args.repo.resolve()))
    from compressai.models.utils import remap_old_keys
    from ldm.xformers_state import disable_xformers
    from utils.common import instantiate_from_config
    from utils.func import update_registered_buffers

    # 复用 08 的模型配置和 FP32 注意力路径，保持发布源码不变。
    disable_xformers()
    config = OmegaConf.load(args.repo / 'configs/model/diffeic.yaml')
    config.params.sync_path = None
    config.params.cond_stage_config.params.version = None
    config.params.calculate_metrics = {}
    pl.seed_everything(args.seed)
    model = instantiate_from_config(config)
    weights = torch.load(args.state, map_location='cpu', weights_only=True)
    weights = remap_old_keys('preprocess_model.entropy_bottleneck', weights)
    for name in ('entropy_bottleneck', 'gaussian_conditional'):
        module = getattr(model.preprocess_model, name)
        prefix = f'preprocess_model.{name}'
        buffers = [key for key, _ in module.named_buffers(recurse=False)
                   if key in ('_quantized_cdf', '_offset', '_cdf_length', 'scale_table')
                   and f'{prefix}.{key}' in weights]
        update_registered_buffers(module, prefix, buffers, weights)
    missing, _ = model.load_state_dict(weights, strict=False)
    missing_params = sorted(set(missing) & set(dict(model.named_parameters())))
    if missing_params:
        raise RuntimeError(f'权重缺少模型参数: {missing_params}')
    del weights
    model.preprocess_model.update(force=True)
    model.freeze()
    return model.to('cuda')


def make_metrics():
    import pyiqa

    return {label: pyiqa.create_metric(name, device='cpu', **options)
            for label, name, options in (
                ('ms_ssim_rgb', 'ms_ssim', {'test_y_channel': False}),
                ('lpips_alex', 'lpips', {}), ('dists', 'dists', {}),
            )}


def evaluate(metrics, ref, pred):
    mse = float(np.mean(((ref.astype(np.float64) - pred.astype(np.float64)) / 255)**2))
    ref_tensor, pred_tensor = [torch.from_numpy(x).movedim(-1, 0)[None].float() / 255
                               for x in (ref, pred)]
    values = {name: float(metric(pred_tensor, ref_tensor).item()) for name, metric in metrics.items()}
    return {'psnr_db': -10 * math.log10(mse) if mse else None, **values}


@torch.no_grad()
def run(args):
    model = make_model(args)
    from model.spaced_sampler import SpacedSampler

    original = np.array(Image.open(args.image).convert('RGB'))
    baseline = np.array(Image.open(args.baseline).convert('RGB'))
    stream_digest = hashlib.sha256(args.stream.read_bytes()).hexdigest()
    baseline_metadata = json.loads(args.baseline_metrics.read_text())
    if (baseline_metadata['stream_sha256'], baseline_metadata['seed'], baseline_metadata['steps']) != (
        stream_digest, args.seed, args.steps
    ):
        raise ValueError('08 元数据中的码流、seed 或步数与本次配置不一致')
    orig_h, orig_w = original.shape[:2]
    hint = model.apply_condition_decompress(str(args.stream))
    recorded_hint, entropy = decode_with_entropy(model, args.stream)
    # 对照一次未插桩的重复解码，区分重复 CUDA 运算的漂移和记录操作。
    stock_replay = model.apply_condition_decompress(str(args.stream))
    hint_max_error = float((hint - recorded_hint).abs().max())
    hint_mean_error = float((hint - recorded_hint).abs().mean())
    stock_max_error = float((hint - stock_replay).abs().max())
    stock_mean_error = float((hint - stock_replay).abs().mean())
    print(f'hint 最大误差: 记录 {hint_max_error:.7g} / 未记录复跑 {stock_max_error:.7g}', flush=True)
    if hint_max_error > max(1e-5, 2 * stock_max_error) or hint_mean_error > max(1e-6, 2 * stock_mean_error):
        raise RuntimeError('记录 CDF 索引的误差超出了未记录重复解码的容差')
    del stock_replay, recorded_hint
    shape = tuple(hint.shape)
    if (shape[0] != 1 or shape[1] != 4 or shape[2:] !=
            tuple(((dim + 63) // 64) * 8 for dim in (orig_h, orig_w))):
        raise ValueError(f'码流解码尺寸与原图不匹配: {shape}')
    maps, percentiles = spatial_maps(hint, entropy, args.seed + 1)
    text = model.get_learned_conditioning([''])
    # 用同一个起始样本及同一份反向随机数状态。独立 CPU RNG 只负责空间打乱。
    x_t = torch.randn(shape, device=model.device, dtype=torch.float32)
    rng_state = torch.cuda.get_rng_state(model.device)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / 'spatial_maps.npz', cdf_entropy=entropy.cpu().numpy(),
                        **{key: value.cpu().numpy() for key, value in maps.items()})

    def reconstruct(condition_hint):
        sampler = SpacedSampler(model, var_type='fixed_small')
        torch.cuda.set_rng_state(rng_state, model.device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        condition = {'c_latent': [condition_hint], 'c_crossattn': [text]}
        latent = sampler.sample(args.steps, shape, condition, x_T=x_t.clone(),
                                unconditional_guidance_scale=1.0, unconditional_conditioning=None, cond_fn=None)
        pixels = ((model.decode_first_stage(latent) + 1) / 2).clamp(0, 1)
        if not torch.isfinite(pixels).all():
            raise ValueError('重建含有非有限值')
        result = (pixels[0].permute(1, 2, 0)[:orig_h, :orig_w] * 255).byte().cpu().numpy()
        torch.cuda.synchronize()
        return result, time.perf_counter() - start

    predictions = {}
    timings = {}
    def run_arm(name, condition_hint):
        print(f'运行 {name}', flush=True)
        predictions[name], timings[name] = reconstruct(condition_hint)
        Image.fromarray(predictions[name]).save(args.output / f'{name}.png')

    run_arm('baseline', hint)
    run_arm('zero_gate', hint * (1 + 0 * maps['entropy'].mean()))
    def verify_replay(ref, pred):
        difference = np.abs(ref.astype(np.int16) - pred.astype(np.int16))
        check = {'max_rgb_code_error': int(difference.max()), 'mean_rgb_code_error': float(difference.mean()),
                 'fraction_rgb_channels_changed': float(np.count_nonzero(difference) / difference.size)}
        if check['max_rgb_code_error'] > 2 or check['mean_rgb_code_error'] > 0.02:
            raise RuntimeError(f'同码流重放误差超出容差: {check}')
        return check

    replay_08 = verify_replay(baseline, predictions['baseline'])
    replay_zero = verify_replay(predictions['baseline'], predictions['zero_gate'])
    print(f'重放 08: {replay_08}; 零门控: {replay_zero}', flush=True)
    for name, local_map in maps.items():
        aligned = F.interpolate(local_map, size=shape[-2:], mode='bilinear', align_corners=False)
        run_arm(name, hint * (1 + args.strength * aligned))

    models = make_metrics()
    values = {name: evaluate(models, original, pred) for name, pred in predictions.items()}
    deltas = {name: {key: value - values['baseline'][key] for key, value in result.items()}
              for name, result in values.items() if name != 'baseline'}
    if hashlib.sha256(args.stream.read_bytes()).hexdigest() != stream_digest:
        raise RuntimeError('输入码流哈希在实验中改变')
    bytes_used = args.stream.stat().st_size
    report = {
        'image': args.image.name, 'stream_bytes': bytes_used, 'stream_sha256': stream_digest,
        'bpp_all_arms': 8 * bytes_used / (orig_h * orig_w), 'ddpm_steps': args.steps, 'seed': args.seed,
        'gate': 'c_latent * (1 + strength * map); DDPM schedule unchanged',
        'strength': args.strength, 'cdf_entropy_p10_p90': percentiles,
        'map_means': {name: float(value.mean()) for name, value in maps.items()},
        'hint_hook_error': {'max_abs': hint_max_error, 'mean_abs': hint_mean_error},
        'hint_uninstrumented_replay_error': {'max_abs': stock_max_error, 'mean_abs': stock_mean_error},
        'replay_vs_08': replay_08, 'replay_zero_vs_baseline': replay_zero,
        'metrics': values, 'delta_vs_baseline': deltas, 'sampling_vae_seconds': timings,
        'torch': torch.__version__, 'pyiqa': version('pyiqa'), 'compressai': version('compressai'),
        'fid': None, 'fid_skip_reason': '单图不估计 FID',
    }
    summary = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output / 'metrics.json').write_text(summary + '\n', encoding='utf-8')
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT / 'third_party/DiffEIC')
    for name in ('state', 'image', 'stream', 'baseline', 'baseline-metrics', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--strength', type=float, default=0.15)
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.strength <= 0.5:
        parser.error('要求 steps >= 1，且 0 < strength <= 0.5')
    run(args)


if __name__ == '__main__':
    main()
