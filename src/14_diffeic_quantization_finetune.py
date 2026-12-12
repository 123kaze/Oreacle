#!/usr/bin/env python3
"""用真实空间量化后的码流条件微调 DiffEIC Control，并做等字节对照。"""

import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

spec = importlib.util.spec_from_file_location('diffeic_rate', Path(__file__).with_name('13_diffeic_rate_matching.py'))
rate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rate)

DIRECTION = {'psnr_db': 1, 'ms_ssim_rgb': 1, 'lpips_alex': -1, 'dists': -1}


class ControlAdapter(nn.Module):
    """零初始化残差支路，接在 Control 第一层特征上。"""

    def __init__(self, model, extra_channels):
        super().__init__()
        channels = control_input(model)[0].out_channels
        self.projection = nn.Sequential(nn.Conv2d(extra_channels, 32, 3, padding=1), nn.SiLU(),
                                        nn.Conv2d(32, channels, 1))
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def forward(self, hints):
        return self.projection(hints)


def control_input(model):
    return model.control_model.control_model.input_blocks[0]


def predict(model, noisy, time_step, hint, text, adapter=None, extra=None):
    condition = {'c_latent': [hint], 'c_crossattn': [text]}
    if adapter is None:
        return model.apply_model(noisy, time_step, condition)
    injection = adapter(extra)
    handle = control_input(model).register_forward_hook(lambda _layer, _args, value: value + injection)
    try:
        return model.apply_model(noisy, time_step, condition)
    finally:
        handle.remove()


def sized_map(value, hint):
    return F.interpolate(value.float(), size=hint.shape[-2:], mode='bilinear', align_corners=False)


def rate_inputs(hint, log2_step):
    return torch.cat((hint, sized_map(log2_step, hint)), dim=1)


def global_schedule(model, steps):
    from model.spaced_sampler import SpacedSampler

    sampler = SpacedSampler(model, var_type='fixed_small')
    sampler.make_schedule(steps)
    timesteps = [int(t) for t in sampler.timesteps]
    alpha = torch.as_tensor(sampler.alphas_cumprod, device=model.device, dtype=torch.float32)
    torch.testing.assert_close(alpha, model.alphas_cumprod[timesteps], rtol=1e-6, atol=1e-8)
    return timesteps, alpha


def local_q_sample(clean, alpha, noise):
    return alpha.sqrt() * clean + (1 - alpha).sqrt() * noise


def local_reverse(x_t, eps, alpha, alpha_prev, noise):
    """从一对累计 alpha 得到原版 fixed-small DDPM 后验，可逐位置广播。"""
    x_clean = (x_t - (1 - alpha).sqrt() * eps) / alpha.sqrt()
    step_alpha = alpha / alpha_prev
    beta = 1 - step_alpha
    remaining = 1 - alpha
    mean = alpha_prev.sqrt() * beta / remaining * x_clean
    mean = mean + step_alpha.sqrt() * (1 - alpha_prev) / remaining * x_t
    variance = (beta * (1 - alpha_prev) / remaining).clamp_min(0)
    return mean + variance.sqrt() * noise


def cuda_generator(model, seed):
    return torch.Generator(device=model.device).manual_seed(seed)


def evaluate_images(args, model, gate, text, label, reconstruct, meta):
    """以种子配对计算全尺寸 RGB 指标，结果按图像聚合。"""
    metrics = gate.make_metrics()
    rows = []
    with (args.output / 'images.jsonl').open('x', encoding='utf-8') as log:
        for name in rate.TEST:
            directory = args.output / name
            directory.mkdir()
            reference = rate.load_pixels(args.images, name)
            h, w = reference.shape[:2]
            item = torch.load(args.cache / 'test' / name / 'conditions.pt', map_location=model.device, weights_only=True)
            row = {'image': name, 'seeds': args.eval_seeds, 'metrics': {}, **meta(name)}
            for arm in label:
                per_seed = []
                for seed in args.eval_seeds:
                    start = time.perf_counter()
                    with torch.no_grad():
                        latent = reconstruct(item, arm, seed + int(name[-2:]), text)
                        pixels = ((model.decode_first_stage(latent) + 1) / 2).clamp(0, 1)
                        if not torch.isfinite(pixels).all():
                            raise RuntimeError(f'{name} {arm} 重建非有限')
                        image = (pixels[0].permute(1, 2, 0)[:h, :w] * 255).byte().cpu().numpy()
                    seconds = time.perf_counter() - start
                    scores = gate.evaluate(metrics, reference, image)
                    per_seed.append({'seed': seed + int(name[-2:]), **scores, 'decode_seconds': seconds})
                    Image.fromarray(image).save(directory / f'{arm}-{seed}.png')
                row['metrics'][arm] = per_seed
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            print(f'{name} 完成 {len(label)} 组、每组 {len(args.eval_seeds)} 个种子', flush=True)
            rows.append(row)
    return rows


def summary_metrics(rows, pairs):
    if not rows:
        return {'images': [], 'mean_metrics': {}, 'comparisons': {}, 'fid': None}
    fixed = {row['image']: {arm: {key: float(np.mean([v[key] for v in seeds])) for key in DIRECTION}
                            for arm, seeds in row['metrics'].items()} for row in rows}
    n = len(rows)
    rng = np.random.default_rng(2026)
    draw = rng.integers(0, n, size=(10_000, n))
    comparisons = {}
    for arm, base in pairs:
        result = {}
        for key, direction in DIRECTION.items():
            delta = np.asarray([image[arm][key] - image[base][key] for image in fixed.values()])
            result[key] = {'difference': float(delta.mean()), 'ci95': np.quantile(delta[draw].mean(1), [.025, .975]).tolist(),
                           'wins': int((delta * direction > 0).sum()), 'ties': int((delta == 0).sum())}
        comparisons[f'{arm}_vs_{base}'] = result
    metrics = {arm: {key: float(np.mean([values[arm][key] for values in fixed.values()])) for key in DIRECTION}
               for arm in next(iter(fixed.values()))}
    return {'images': list(fixed), 'mean_metrics': metrics, 'comparisons': comparisons, 'fid': None,
            'fid_skip_reason': '留出图像数量不足以解释 FID'}


def train_settings(parser):
    rate.common_arguments(parser)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=240)
    parser.add_argument('--learning-rate', type=float, default=2e-4)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--eval-seeds', type=int, nargs='+', default=(231, 1231))


def load_patches(cache):
    manifest = json.loads((cache / 'training.json').read_text())
    if (tuple(manifest['train_images']), tuple(manifest['test_images']), tuple(manifest['calibration_images'])) != (
        rate.TRAIN, rate.TEST, rate.CALIBRATION
    ) or {row['image'] for row in manifest['patches']} != set(rate.TRAIN):
        raise ValueError('训练缓存的 Kodak 分割与实验协议不一致')
    return [torch.load(cache / 'train' / row['directory'] / 'conditions.pt', weights_only=True)
            for row in manifest['patches']]


def fit(model, args, arms, extra_channels, batch, infer_epsilon, text):
    """每组从相同初始化出发，复用同一训练块序列、时间步和高斯噪声。"""
    patches = load_patches(args.cache)
    rng = np.random.default_rng(args.seed)
    order = np.concatenate([rng.permutation(len(patches)) for _ in range((args.updates + len(patches) - 1) // len(patches))])
    modules = [(module, flag, getattr(module, flag)) for module in model.modules()
               for flag in ('use_checkpoint', 'checkpoint') if isinstance(getattr(module, flag, None), bool)]
    for module, flag, _ in modules:
        # 上游旧式 autograd checkpoint 会对冻结参数请求梯度。
        setattr(module, flag, False)
    adapters = {}
    try:
        for arm in arms:
            torch.manual_seed(args.seed)
            adapter = ControlAdapter(model, extra_channels).to(model.device)
            optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.learning_rate)
            rng_gpu = cuda_generator(model, args.seed)
            losses = []
            torch.cuda.reset_peak_memory_stats(model.device)
            for update, index in enumerate(order[:args.updates], 1):
                item = patches[index]
                clean = item['ref'].to(model.device)
                timestep = torch.randint(0, model.num_timesteps, (1,), generator=rng_gpu, device=model.device)
                noise = torch.randn(clean.shape, generator=rng_gpu, device=model.device)
                hint, extra, alpha = batch(item, arm, timestep, model.device)
                noisy = local_q_sample(clean, alpha, noise)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    epsilon = infer_epsilon(model, noisy, timestep, hint, text, adapter, extra)
                    loss = F.mse_loss(epsilon.float(), noise)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
                if update == 1 and (norm.item() == 0 or not all(p.grad is not None for p in adapter.parameters())):
                    raise RuntimeError(f'{arm}: Control 适配器没有梯度')
                optimizer.step()
                losses.append(float(loss.detach()))
                if update == 1 or update % 40 == 0 or update == args.updates:
                    print(f'{arm} 微调 {update}/{args.updates}, 最近 loss={np.mean(losses[-40:]):.5f}', flush=True)
            adapter.eval()
            adapters[arm] = adapter
            torch.save(adapter.state_dict(), args.output / f'{arm}-control.pt')
            rate.save_json(args.output / f'{arm}-train.json', {'updates': args.updates, 'learning_rate': args.learning_rate,
                           'seed': args.seed, 'parameters': sum(p.numel() for p in adapter.parameters()), 'losses': losses,
                           'order': order[:args.updates].tolist(),
                           'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated(model.device) / 2**20,
                           'peak_cuda_reserved_mib': torch.cuda.max_memory_reserved(model.device) / 2**20})
    finally:
        for module, flag, original in modules:
            setattr(module, flag, original)
    return adapters


def setup(args, parser):
    if args.updates < 1 or args.learning_rate <= 0 or not 2 <= args.steps <= 1000:
        parser.error('微调步数、学习率和采样步数超出范围')
    if len(set(args.eval_seeds)) != len(args.eval_seeds):
        parser.error('评估种子必须各不相同')
    gate = rate.sq.load_gate_methods(args.gate_script)
    model = gate.make_model(args)
    if model.parameterization != 'eps':
        raise ValueError('试验需要 epsilon 参数化的 DiffEIC')
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        text = model.get_learned_conditioning([''])
    return gate, model, text


def sample(model, timesteps, profile, hint, text, seed, adapter):
    generator = cuda_generator(model, seed)
    noisy = torch.randn(hint.shape, device=model.device, generator=generator)
    alphas = [value[0] for value in profile]
    previous = [torch.ones_like(alphas[0]), *alphas[:-1]]
    for index in reversed(range(len(timesteps))):
        alpha, features = profile[index]
        timestep = torch.full((hint.shape[0],), timesteps[index], device=model.device, dtype=torch.long)
        eps = predict(model, noisy, timestep, hint, text, adapter, features)
        noise = torch.randn(noisy.shape, device=model.device, generator=generator)
        noisy = local_reverse(noisy, eps, alpha, previous[index], noise)
    return noisy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    train_settings(parser)
    args = parser.parse_args()
    gate, model, text = setup(args, parser)
    rate_report = json.loads((args.cache / 'rate.json').read_text())

    def training_batch(item, arm, timestep, device):
        converted = item['quant'][arm]
        hint = converted['hint'].to(device)
        return hint, rate_inputs(hint, converted['log2_step'].to(device)), model.alphas_cumprod[timestep].view(-1, 1, 1, 1)

    adapters = fit(model, args, rate.ARMS, 5, training_batch, predict, text)
    timesteps, alphas = global_schedule(model, args.steps)

    def reconstruct(item, label, seed, conditioning):
        arm, state = label.split('_')
        converted = item['quant'][arm]
        hint = converted['hint']
        features = rate_inputs(hint, converted['log2_step'])
        profile = [(alpha, features) for alpha in alphas]
        adapter = adapters[arm] if state == 'tuned' else None
        return sample(model, timesteps, profile, hint, conditioning, seed, adapter)

    def metadata(name):
        entry = rate_report['test'][name]
        return {'matched': entry['matched'], 'actual_bpp': {arm: info['bpp'] for arm, info in entry['arms'].items()}}

    labels = [f'{arm}_{state}' for state in ('frozen', 'tuned') for arm in rate.ARMS]
    rows = evaluate_images(args, model, gate, text, labels, reconstruct, metadata)
    matched = [row for row in rows if row['matched']]
    pairs = [(f'entropy_{state}', f'{control}_{state}') for state in ('frozen', 'tuned')
             for control in ('uniform', 'shuffled')]
    pairs.extend((f'{arm}_tuned', f'{arm}_frozen') for arm in rate.ARMS)
    summary = summary_metrics(matched, pairs)
    summary['all_images'] = summary_metrics(rows, pairs)
    summary['rate'] = rate_report
    summary['matched_count'] = len(matched)
    summary['timesteps'] = timesteps
    summary['updates_per_arm'] = args.updates
    summary['eval_seeds'] = args.eval_seeds
    rate.save_json(args.output / 'summary.json', summary)


if __name__ == '__main__':
    main()
