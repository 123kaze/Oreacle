#!/usr/bin/env python3
"""独立运行一张图的 DiffEIC 原版基线，不改第三方源码。"""

import argparse
import hashlib
import json
import math
import sys
import time
from importlib.metadata import version
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SD_SHA256 = '88ecb782561455673c4b78d05093494b9c539fc6bfc08f3a9a4a0dd7b0b10f36'
LC_SHA256 = 'bdea9c386e5b0387df5015ed6767a483d4961442f4a77a1c9a30149b14ad6a89'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(sd_path, lc_path, output):
    """验证指定公开权重，以受限加载器剥离 SD 的训练元数据。"""
    import numpy as np
    import torch
    from numpy.core.multiarray import scalar as original_scalar

    for path, expected in ((sd_path, SD_SHA256), (lc_path, LC_SHA256)):
        if sha256(path) != expected:
            raise ValueError(f'权重 SHA-256 不匹配: {path}')

    # 只为旧 checkpoint 的训练回调对象提供一个惰性的占位类型。
    class ModelCheckpoint:
        pass

    ModelCheckpoint.__module__ = 'pytorch_lightning.callbacks.model_checkpoint'
    ModelCheckpoint.__qualname__ = 'ModelCheckpoint'
    if original_scalar.__module__ == 'numpy.core.multiarray':
        scalar = original_scalar
    else:
        # NumPy 2 的模块名变为 numpy._core。为旧档案保留全局名称。
        def scalar(dtype, value):
            if not isinstance(dtype, np.dtype) or dtype.hasobject:
                raise ValueError('不支持的 NumPy scalar dtype')
            return original_scalar(dtype, value)

        scalar.__module__ = 'numpy.core.multiarray'
        scalar.__qualname__ = 'scalar'

    dtypes = [type(np.dtype(name)) for name in ('float32', 'float64', 'int32', 'int64')]
    with torch.serialization.safe_globals([ModelCheckpoint, scalar, np.dtype, *dtypes]):
        sd = torch.load(sd_path, map_location='cpu', weights_only=True, mmap=True)['state_dict']
    lc = torch.load(lc_path, map_location='cpu', weights_only=True, mmap=True)['state_dict']
    state = {**sd, **lc}
    if not state or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError('合并后的 state_dict 必须只包含张量')
    with output.open('xb') as target:
        torch.save(state, target)
    print(f'合并并校验 {len(state)} 个张量: {output}', flush=True)


def measure(torch, action):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    value = action()
    torch.cuda.synchronize()
    statistics = {
        'seconds': time.perf_counter() - start,
        'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
        'peak_cuda_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
    }
    return value, statistics


def score(torch, np, ref, pred, skip_learned=False):
    import pyiqa

    if ref.shape != pred.shape:
        raise ValueError(f'参考图和重建图尺寸不同: {ref.shape} != {pred.shape}')
    error = (ref.astype(np.float64) - pred.astype(np.float64)) / 255.0
    mse = float(np.mean(error**2))
    metrics = {'psnr_db': -10 * math.log10(mse) if mse else None}
    failures = {}
    inputs = [torch.from_numpy(img.copy()).movedim(-1, 0)[None].float() / 255.0
              for img in (pred, ref)]
    for result_name, metric_name, options in (
        ('ms_ssim_rgb', 'ms_ssim', {'test_y_channel': False}),
        ('lpips_alex', 'lpips', {}),
        ('dists', 'dists', {}),
    ):
        if skip_learned and result_name != 'ms_ssim_rgb':
            continue
        try:
            metric = pyiqa.create_metric(metric_name, device='cpu', **options)
            value = float(metric(*inputs).item())
            if not math.isfinite(value):
                raise ValueError('指标不是有限值')
            metrics[result_name] = value
        except Exception as error:
            # 可选指标失败时保留码流、重建和已经测出的指标。
            failures[result_name] = f'{type(error).__name__}: {error}'
            print(f'{result_name} 计算失败: {failures[result_name]}', file=sys.stderr)
    return metrics, failures


def run(args):
    import numpy as np
    import pytorch_lightning as pl
    import torch
    from omegaconf import OmegaConf
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError('本实验需要 CUDA')
    sys.path.insert(0, str(args.repo.resolve()))
    from ldm.xformers_state import disable_xformers, is_xformers_available
    from model.spaced_sampler import SpacedSampler
    from utils.common import instantiate_from_config
    from utils.func import update_registered_buffers
    from utils.image import pad

    if args.disable_xformers:
        disable_xformers()
    config = OmegaConf.load(args.repo / 'configs/model/diffeic.yaml')
    # 只跳过会联网或会被合并权重覆盖的初始化。所有模型参数必须可加载。
    config.params.sync_path = None
    config.params.cond_stage_config.params.version = None
    config.params.calculate_metrics = {}
    pl.seed_everything(args.seed)
    model = instantiate_from_config(config)
    state = torch.load(args.state, map_location='cpu', weights_only=True)
    if all(key.startswith('module.') for key in state):
        state = {key[len('module.'):]: value for key, value in state.items()}
    # CompressAI 新版把旧的 _matrix0 等参数改成 matrices.0 等名称。
    try:
        from compressai.models.utils import remap_old_keys
    except ImportError:
        pass
    else:
        state = remap_old_keys('preprocess_model.entropy_bottleneck', state)
    for name in ('entropy_bottleneck', 'gaussian_conditional'):
        submodule = getattr(model.preprocess_model, name)
        prefix = f'preprocess_model.{name}'
        buffers = [key for key, _ in submodule.named_buffers(recurse=False)
                   if key in ('_quantized_cdf', '_offset', '_cdf_length', 'scale_table')
                   and f'{prefix}.{key}' in state]
        update_registered_buffers(submodule, prefix, buffers, state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_params = sorted(set(missing).intersection(dict(model.named_parameters())))
    if missing_params:
        raise RuntimeError(f'权重缺少模型参数: {missing_params}')
    del state
    model.preprocess_model.update(force=True)
    model.freeze()
    model.to('cuda')

    args.output.mkdir(parents=True, exist_ok=False)
    stream_path = args.output / f'{args.image.stem}.bin'
    image = np.array(Image.open(args.image).convert('RGB'))
    orig_h, orig_w = image.shape[:2]
    padded = pad(image, scale=64)
    pad_h, pad_w = padded.shape[:2]
    shape = (1, 4, pad_h // 8, pad_w // 8)

    def encode():
        control = torch.tensor(padded, device=model.device).permute(2, 0, 1)[None]
        control = control.float().contiguous() / 255.0
        return model.apply_condition_compress(control, str(stream_path), pad_h, pad_w)

    def decode():
        hint = model.apply_condition_decompress(str(stream_path))
        if tuple(hint.shape) != shape or not torch.isfinite(hint).all():
            raise ValueError(f'解码后的引导特征尺寸或取值无效: {tuple(hint.shape)}')
        condition = {'c_latent': [hint], 'c_crossattn': [model.get_learned_conditioning([''])]}
        sampler = SpacedSampler(model, var_type='fixed_small')
        latent = sampler.sample(args.steps, shape, condition, x_T=torch.randn(shape, device=model.device),
                                unconditional_guidance_scale=1.0, unconditional_conditioning=None, cond_fn=None)
        pixels = ((model.decode_first_stage(latent) + 1) / 2).clamp(0, 1)
        if not torch.isfinite(pixels).all():
            raise ValueError('重建含有非有限值')
        return (pixels[0].permute(1, 2, 0)[:orig_h, :orig_w] * 255).byte().cpu().numpy()

    with torch.no_grad():
        padded_bpp, encoding = measure(torch, encode)
        stream_bytes = stream_path.stat().st_size
        if stream_bytes <= 20 or not math.isclose(padded_bpp, 8 * stream_bytes / (pad_h * pad_w)):
            raise ValueError('码流大小与官方返回的 bpp 不一致')
        reconstruction, decoding = measure(torch, decode)
        Image.fromarray(reconstruction).save(args.output / args.image.name)
        metrics, failures = score(torch, np, image, reconstruction, args.skip_learned_metrics)

    report = {
        'image': args.image.name, 'height': orig_h, 'width': orig_w,
        'padded_height': pad_h, 'padded_width': pad_w,
        'stream_bytes': stream_bytes, 'stream_sha256': sha256(stream_path),
        'bpp': 8 * stream_bytes / (orig_h * orig_w), 'padded_bpp': padded_bpp,
        'sampler': 'ddpm', 'steps': args.steps, 'seed': args.seed,
        'parameter_dtype': str(next(model.parameters()).dtype),
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'xformers_available': is_xformers_available(),
        'compressai': version('compressai'), 'pyiqa': version('pyiqa'),
        'checkpoint_missing_buffers': list(missing), 'checkpoint_unexpected_keys': list(unexpected),
        'encode_first_image': encoding, 'decode_first_image': decoding,
        'metrics': metrics, 'metric_failures': failures,
        'learned_metrics_deferred': args.skip_learned_metrics,
        'fid': None, 'fid_skip_reason': '单张图不能用于估计分布 FID',
    }
    summary = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output / 'metrics.json').write_text(summary + '\n', encoding='utf-8')
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    convert = modes.add_parser('prepare', help='受限加载并合并权重，仅执行一次')
    for name in ('sd', 'lc', 'output'):
        convert.add_argument(f'--{name}', type=Path, required=True)
    smoke = modes.add_parser('run', help='执行单图实码流往返')
    smoke.add_argument('--repo', type=Path, default=ROOT / 'third_party/DiffEIC')
    for name in ('state', 'image', 'output'):
        smoke.add_argument(f'--{name}', type=Path, required=True)
    smoke.add_argument('--steps', type=int, default=50)
    smoke.add_argument('--seed', type=int, default=231)
    smoke.add_argument('--disable-xformers', action='store_true')
    smoke.add_argument('--skip-learned-metrics', action='store_true')
    evaluation = modes.add_parser('score', help='只评估已保存的重建，不重跑模型')
    for name in ('image', 'reconstruction', 'output'):
        evaluation.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.sd, args.lc, args.output)
    elif args.mode == 'score':
        import numpy as np
        import torch
        from PIL import Image

        torch.set_num_threads(min(4, torch.get_num_threads()))
        ref, pred = (np.array(Image.open(path).convert('RGB'))
                     for path in (args.image, args.reconstruction))
        with torch.no_grad():
            metrics, failures = score(torch, np, ref, pred)
        summary = json.dumps({'metrics': metrics, 'metric_failures': failures, 'pyiqa': version('pyiqa')},
                             indent=2, ensure_ascii=False, allow_nan=False)
        with args.output.open('x', encoding='utf-8') as target:
            target.write(summary + '\n')
        print(summary, flush=True)
    elif args.steps <= 0:
        parser.error('--steps 必须大于 0')
    else:
        run(args)


if __name__ == '__main__':
    main()
