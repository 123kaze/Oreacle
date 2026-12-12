#!/usr/bin/env python3
"""复用 10 的 Kodak 码流和随机种子，验证局部熵门控反号。"""

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
ARMS = ('negative_entropy', 'negative_shuffled')
CONTROLS = ('baseline', 'uniform', 'shuffled', 'texture', 'entropy', 'negative_shuffled')
DIRECTION = {'psnr_db': 1, 'ms_ssim_rgb': 1, 'lpips_alex': -1, 'dists': -1}
STEPS = 50
STRENGTH = 0.15
SEED = 231


def load_methods(path):
    spec = importlib.util.spec_from_file_location('entropy_gate_methods', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'无法加载 09 的工具函数: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def negative_gain(local_map, mean_entropy):
    return 1.0 + STRENGTH * (2 * mean_entropy - local_map)


def summarize(rows):
    rng = np.random.default_rng(2026)
    n = len(rows)
    draw = rng.integers(0, n, size=(10_000, n))
    tests = {}
    for control in CONTROLS:
        tests[control] = {}
        for metric, sign in DIRECTION.items():
            delta = np.array([r['metrics']['negative_entropy'][metric] - r['metrics'][control][metric]
                              for r in rows])
            tests[control][metric] = {
                'mean_negative_entropy_minus_control': float(delta.mean()),
                'image_bootstrap_95ci': np.quantile(delta[draw].mean(axis=1), [0.025, 0.975]).tolist(),
                'negative_entropy_wins': int(np.sum(sign * delta > 0)),
                'ties': int(np.sum(delta == 0)),
            }
    return {'analysis': '探索性：在 10 的同一批 Kodak 图上做反号检验',
            'n': n, 'mean_bpp': float(np.mean([r['bpp'] for r in rows])),
            'strength': STRENGTH, 'ddpm_steps': STEPS,
            'gain': '1 + 0.15 * (2 * mean(h) - h_i)',
            'mean_metrics': {arm: {metric: float(np.mean([r['metrics'][arm][metric] for r in rows]))
                                   for metric in DIRECTION} for arm in dict.fromkeys((*CONTROLS, *ARMS))},
            'negative_entropy_vs_control': tests, 'baseline_replay': rows[0]['baseline_replay'],
            'fid': None, 'fid_skip_reason': 'Kodak 样本数不足以解释 FID'}


@torch.no_grad()
def run(args):
    old = [json.loads(line) for line in (args.prior / 'images.jsonl').read_text().splitlines()]
    if [r['image'] for r in old] != [f'kodim{i:02}.png' for i in range(2, 25)]:
        raise ValueError('需要 10 的原始 23 张逐图记录')
    if any((r['seed'], r['steps'], r['strength']) != (SEED + i - 1, STEPS, STRENGTH)
           for i, r in enumerate(old, 2)):
        raise ValueError('逐图种子、步数或强度与 10 不一致')
    methods = load_methods(args.gate_script)
    model = methods.make_model(args)
    from model.spaced_sampler import SpacedSampler

    torch.set_num_threads(min(4, torch.get_num_threads()))
    metrics = methods.make_metrics()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    with (args.output / 'images.jsonl').open('x', encoding='utf-8', buffering=1) as log:
        for index, prior in enumerate(old):
            image = args.input / prior['image']
            ref = np.array(Image.open(image).convert('RGB'))
            h, w = ref.shape[:2]
            previous = args.prior / image.stem
            stream = previous / f'{image.stem}.bin'
            stream_bytes = stream.read_bytes()
            if (len(stream_bytes) != prior['stream_bytes']
                    or hashlib.sha256(stream_bytes).hexdigest() != prior['stream_sha256']
                    or not np.isclose(8 * len(stream_bytes) / (h * w), prior['bpp'])):
                raise ValueError(f'{image.name}: 码流、哈希或 bpp 与 10 不一致')

            hint = model.apply_condition_decompress(str(stream))
            traced_hint, entropy = methods.decode_with_entropy(model, stream)
            replay = model.apply_condition_decompress(str(stream))
            trace_mae = float((hint - traced_hint).abs().mean())
            replay_mae = float((hint - replay).abs().mean())
            if trace_mae > max(1e-5, 3 * replay_mae) or not torch.isfinite(hint).all():
                raise ValueError(f'{image.name}: CDF 记录与正常重放的条件误差异常')
            del traced_hint, replay
            maps, _ = methods.spatial_maps(hint, entropy, prior['seed'] + 1)
            text = model.get_learned_conditioning([''])
            torch.cuda.manual_seed(prior['seed'])
            x_t = torch.randn(hint.shape, device=model.device, dtype=torch.float32)
            reverse_rng = torch.cuda.get_rng_state(model.device)

            def reconstruct(condition_hint):
                sampler = SpacedSampler(model, var_type='fixed_small')
                torch.cuda.set_rng_state(reverse_rng, model.device)
                torch.cuda.synchronize()
                start = time.perf_counter()
                latent = sampler.sample(STEPS, tuple(hint.shape), {'c_latent': [condition_hint], 'c_crossattn': [text]},
                                        unconditional_guidance_scale=1.0, unconditional_conditioning=None,
                                        cond_fn=None, x_T=x_t.clone())
                pixels = ((model.decode_first_stage(latent) + 1) / 2).clamp(0, 1)
                if not torch.isfinite(pixels).all():
                    raise ValueError(f'{image.name}: 重建含有非有限值')
                pred = (pixels[0].permute(1, 2, 0)[:h, :w] * 255).byte().cpu().numpy()
                torch.cuda.synchronize()
                return pred, time.perf_counter() - start

            check = None
            if index == 0:
                actual, _ = reconstruct(hint)
                expected = np.array(Image.open(previous / 'baseline.png').convert('RGB'))
                difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
                check = {'image': image.name, 'max_rgb_error': int(difference.max()),
                         'mean_rgb_error': float(difference.mean())}
                print(f'原版重放校验: {check}', flush=True)
                if check['max_rgb_error'] > 2 or check['mean_rgb_error'] > 0.1:
                    raise RuntimeError('随机性或解码路径与 10 不一致')

            mu = maps['entropy'].mean()
            uniform_gain = float(1 + STRENGTH * mu)
            scores = dict(prior['metrics'])
            gains, timing = {}, {}
            out = args.output / image.stem
            out.mkdir()
            for arm, name in zip(ARMS, ('entropy', 'shuffled')):
                local = F.interpolate(maps[name], size=hint.shape[-2:], mode='bilinear', align_corners=False)
                gain = negative_gain(local, mu)
                mean_gain = float(gain.mean())
                if not np.isclose(mean_gain, uniform_gain, rtol=0, atol=1e-6):
                    raise ValueError(f'{image.name}: {arm} 的平均增益没有匹配常量组')
                gains[arm] = mean_gain
                pred, timing[arm] = reconstruct(hint * gain)
                Image.fromarray(pred).save(out / f'{arm}.png')
                scores[arm] = methods.evaluate(metrics, ref, pred)
            if stream.read_bytes() != stream_bytes:
                raise RuntimeError('只读实验意外修改了上轮码流')
            row = {'image': image.name, 'seed': prior['seed'], 'bpp': prior['bpp'],
                   'stream_sha256': prior['stream_sha256'], 'metrics': scores,
                   'uniform_gain': uniform_gain, 'negative_mean_gains': gains,
                   'baseline_replay': check, 'sampling_vae_seconds': timing}
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            print(f'{len(rows):02}/23 {image.stem} LPIPS: '
                  f'反向 {scores["negative_entropy"]["lpips_alex"]:.5f}, '
                  f'反向打乱 {scores["negative_shuffled"]["lpips_alex"]:.5f}, '
                  f'常量 {scores["uniform"]["lpips_alex"]:.5f}', flush=True)
    summary = summarize(rows)
    summary['runtime'] = {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name()}
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output / 'summary.json').write_text(text + '\n', encoding='utf-8')
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT / 'third_party/DiffEIC')
    parser.add_argument('--gate-script', type=Path, default=Path(__file__).with_name('09_diffeic_entropy_gate.py'))
    for name in ('state', 'input', 'prior', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.set_defaults(seed=SEED)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
