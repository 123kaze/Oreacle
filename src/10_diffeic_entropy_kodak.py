#!/usr/bin/env python3
"""在 Kodak 留出图上验证 09 的固定同码流门控，不调参。"""

import argparse
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
ARMS = ('baseline', 'uniform', 'shuffled', 'texture', 'entropy')
DIRECTION = {'psnr_db': 1, 'ms_ssim_rgb': 1, 'lpips_alex': -1, 'dists': -1}
STRATEGY = '同码流、DDPM 50 步、FP32；固定门控强度 0.15；不含试跑图 kodim01'


def load_gate_script(path):
    spec = importlib.util.spec_from_file_location('entropy_gate_methods', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'无法读取 09 实验脚本: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summarize(rows):
    if not rows:
        raise ValueError('没有可汇总的图像')
    rng = np.random.default_rng(2026)
    n = len(rows)
    draw = rng.integers(0, n, size=(10_000, n))
    comparisons = {}
    for other in ARMS[:-1]:
        comparisons[other] = {}
        for key, direction in DIRECTION.items():
            delta = np.array([row['metrics']['entropy'][key] - row['metrics'][other][key] for row in rows])
            ci = np.quantile(delta[draw].mean(axis=1), [0.025, 0.975])
            comparisons[other][key] = {'mean_entropy_minus_control': float(delta.mean()),
                                       'image_bootstrap_95ci': ci.tolist(),
                                       'entropy_wins': int(np.sum(delta * direction > 0)),
                                       'ties': int(np.sum(delta == 0))}
    return {
        'strategy': STRATEGY, 'n': n, 'cohort': [row['image'] for row in rows],
        'mean_bpp': float(np.mean([row['bpp'] for row in rows])),
        'mean_metrics': {arm: {key: float(np.mean([r['metrics'][arm][key] for r in rows]))
                               for key in DIRECTION} for arm in ARMS},
        'entropy_vs_control': comparisons, 'fid': None,
        'fid_skip_reason': 'Kodak 样本数不足以解释 FID',
    }


@torch.no_grad()
def run(args):
    methods = load_gate_script(args.gate_script)
    model = methods.make_model(args)
    from model.spaced_sampler import SpacedSampler
    from utils.image import pad

    torch.set_num_threads(min(4, torch.get_num_threads()))
    metrics = methods.make_metrics()
    images = [args.input / f'kodim{index:02}.png' for index in range(2, 25)]
    missing = [path.name for path in images if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'缺少留出图像: {missing}')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    with (args.output / 'images.jsonl').open('x', encoding='utf-8', buffering=1) as log:
        for index, image_path in enumerate(images, 2):
            ref = np.array(Image.open(image_path).convert('RGB'))
            padded = pad(ref, scale=64)
            h, w = ref.shape[:2]
            pad_h, pad_w = padded.shape[:2]
            output = args.output / image_path.stem
            output.mkdir()
            stream = output / f'{image_path.stem}.bin'
            # 这份文件仅编码一次；后续各组不重编码。
            control = torch.tensor(padded, device=model.device).permute(2, 0, 1)[None]
            control = control.float().contiguous() / 255.0
            padded_bpp = model.apply_condition_compress(control, str(stream), pad_h, pad_w)
            stream_bytes = stream.read_bytes()
            if len(stream_bytes) <= 20 or not math.isclose(padded_bpp, 8 * len(stream_bytes) / (pad_h * pad_w)):
                raise ValueError(f'{image_path.name}: 码流大小与原版返回的 bpp 不符')
            del control

            hint = model.apply_condition_decompress(str(stream))
            traced_hint, cdf_entropy = methods.decode_with_entropy(model, stream)
            replay_hint = model.apply_condition_decompress(str(stream))
            trace_error = float((hint - traced_hint).abs().mean())
            replay_error = float((hint - replay_hint).abs().mean())
            if trace_error > max(1e-5, 3 * replay_error) or not torch.isfinite(hint).all():
                raise ValueError(f'{image_path.name}: 记录索引导致的条件误差异常: {trace_error} / {replay_error}')
            del traced_hint, replay_hint
            seed = args.seed + index - 1
            maps, percentiles = methods.spatial_maps(hint, cdf_entropy, seed + 1)
            text = model.get_learned_conditioning([''])
            torch.cuda.manual_seed(seed)
            x_t = torch.randn(hint.shape, device=model.device, dtype=torch.float32)
            reverse_rng = torch.cuda.get_rng_state(model.device)

            def reconstruct(condition_hint):
                sampler = SpacedSampler(model, var_type='fixed_small')
                torch.cuda.set_rng_state(reverse_rng, model.device)
                torch.cuda.synchronize()
                start = time.perf_counter()
                condition = {'c_latent': [condition_hint], 'c_crossattn': [text]}
                latent = sampler.sample(args.steps, tuple(hint.shape), condition, x_T=x_t.clone(),
                                        unconditional_guidance_scale=1.0, unconditional_conditioning=None, cond_fn=None)
                pixels = ((model.decode_first_stage(latent) + 1) / 2).clamp(0, 1)
                if not torch.isfinite(pixels).all():
                    raise ValueError(f'{image_path.name}: 重建含有非有限值')
                pred = (pixels[0].permute(1, 2, 0)[:h, :w] * 255).byte().cpu().numpy()
                torch.cuda.synchronize()
                return pred, time.perf_counter() - start

            scores = {}
            seconds = {}
            for arm in ARMS:
                if arm == 'baseline':
                    condition_hint = hint
                else:
                    aligned = F.interpolate(maps[arm], size=hint.shape[-2:], mode='bilinear', align_corners=False)
                    condition_hint = hint * (1 + args.strength * aligned)
                pred, seconds[arm] = reconstruct(condition_hint)
                if index == 2 and arm == 'baseline':
                    zero, _ = reconstruct(hint * (1 + 0 * maps['entropy'].mean()))
                    if not np.array_equal(pred, zero):
                        raise RuntimeError('首张留出图的零门控不是逐像素一致')
                Image.fromarray(pred).save(output / f'{arm}.png')
                scores[arm] = methods.evaluate(metrics, ref, pred)
            if stream.read_bytes() != stream_bytes:
                raise RuntimeError(f'{image_path.name}: 实验意外改变了输入码流')
            row = {
                'image': image_path.name, 'bpp': 8 * len(stream_bytes) / (h * w),
                'padded_bpp': padded_bpp, 'stream_bytes': len(stream_bytes),
                'stream_sha256': hashlib.sha256(stream_bytes).hexdigest(),
                'seed': seed, 'steps': args.steps, 'strength': args.strength,
                'cdf_entropy_p10_p90': percentiles, 'hint_mae_hook': trace_error,
                'hint_mae_uninstrumented_replay': replay_error,
                'metrics': scores, 'sampling_vae_seconds': seconds,
            }
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            print(f'{len(rows):02}/23 {image_path.stem}: {row["bpp"]:.5f} bpp, '
                  f'LPIPS base {scores["baseline"]["lpips_alex"]:.5f}, '
                  f'uniform {scores["uniform"]["lpips_alex"]:.5f}, '
                  f'entropy {scores["entropy"]["lpips_alex"]:.5f}', flush=True)
    summary = summarize(rows)
    summary['runtime'] = {'torch': torch.__version__, 'cuda': torch.version.cuda,
                          'gpu': torch.cuda.get_device_name(), 'seed_start': args.seed + 1}
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output / 'summary.json').write_text(text + '\n', encoding='utf-8')
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT / 'third_party/DiffEIC')
    parser.add_argument('--gate-script', type=Path, default=Path(__file__).with_name('09_diffeic_entropy_gate.py'))
    for name in ('state', 'input', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.set_defaults(seed=231, steps=50, strength=0.15)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
