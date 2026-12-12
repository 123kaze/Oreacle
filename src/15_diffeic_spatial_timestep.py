#!/usr/bin/env python3
"""DiffEIC 的逐位置 DDPM 时间表、局部时间嵌入与等预算微调。"""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location('diffeic_finetune', Path(__file__).with_name('14_diffeic_quantization_finetune.py'))
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
rate = shared.rate
ARMS = ('global', 'entropy', 'shuffled')


class SpatialSchedule:
    """离散基准时间表的局部 log-SNR 位移，训练和采样使用同一函数。"""

    def __init__(self, alphas, strength):
        self.alphas = alphas.float()
        self.logsnr = torch.logit(self.alphas)
        self.lower = self.logsnr[-1]
        self.span = self.logsnr[0] - self.lower
        if (not torch.isfinite(self.logsnr).all() or not (self.logsnr.diff() < 0).all()
                or not 0 < strength * math.pi < float(self.span)):
            raise ValueError('要求严格单调的基准时间表和足够小的 log-SNR 位移')
        self.strength = strength

    def parameters(self, t, centered):
        base = self.logsnr[t].view(-1, 1, 1, 1)
        phase = (base - self.lower) / self.span
        # 高熵格中段用更低 log-SNR。两端严格回到原版，空间平均保持原版。
        interior = ((t > 0) & (t < len(self.alphas) - 1)).view(-1, 1, 1, 1)
        offset = -self.strength * (math.pi * phase).sin() * centered * interior
        local = base + offset
        alpha = torch.where(offset == 0, self.alphas[t].view(-1, 1, 1, 1), local.sigmoid())

        # 逆查 log-SNR 对应的分数时间步，把 2D 时间特征直接送进 Control。
        coordinate = -local.contiguous()
        upper = torch.searchsorted(-self.logsnr, coordinate).clamp(1, len(self.alphas) - 1)
        lower = upper - 1
        fraction = (local - self.logsnr[lower]) / (self.logsnr[upper] - self.logsnr[lower])
        fractional_t = lower + fraction.clamp(0, 1)
        fractional_t = torch.where(offset == 0, t.view(-1, 1, 1, 1), fractional_t)
        scaled = fractional_t / (len(self.alphas) - 1)
        features = torch.cat((scaled, (2 * math.pi * scaled).sin(), (2 * math.pi * scaled).cos(),
                              local / 8, offset), dim=1)
        return alpha, features, local, fractional_t


def maps(entropy, hint, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    flat = entropy.detach().cpu().flatten()
    lo, hi = torch.quantile(flat, flat.new_tensor([.1, .9]))
    normalized = ((flat - lo) / (hi - lo).clamp_min(1e-8)).clamp(0, 1)
    normalized = normalized - normalized.mean()
    if arm == 'shuffled':
        key = hashlib.sha256(flat.numpy().astype('<f4', copy=False).tobytes()).digest()
        generator = torch.Generator().manual_seed(int.from_bytes(key[:8], 'big'))
        normalized = normalized[torch.randperm(len(flat), generator=generator)]
    elif arm == 'global':
        normalized = torch.zeros_like(normalized)
    grid = normalized.reshape(entropy.shape).to(hint.device)
    # 最近邻保持 /16 熵图的精确直方图，映射到 /8 扩散格。
    return F.interpolate(grid, size=hint.shape[-2:], mode='nearest')


def verify_schedule(schedule, grid):
    t = torch.arange(len(schedule.alphas), device=grid.device)
    alpha, _, logsnr, dense_t = schedule.parameters(t, grid)
    if not (alpha.diff(dim=0) < 0).all() or not (dense_t.diff(dim=0) > 0).all():
        raise RuntimeError('发现非单调的逐位置时间表')
    torch.testing.assert_close(logsnr.mean(dim=(-2, -1)).flatten(), schedule.logsnr, rtol=0, atol=2e-6)
    for step in (0, len(schedule.alphas) - 1):
        expected = schedule.alphas[step].expand_as(alpha[step])
        torch.testing.assert_close(alpha[step], expected, rtol=0, atol=0)
    return {'max_timestep_displacement': float((dense_t - t.reshape(-1, 1, 1, 1)).abs().max()),
            'max_spatial_timestep_range': float((dense_t.amax((-2, -1)) - dense_t.amin((-2, -1))).max()),
            'max_spatial_mean_logsnr_error': float((logsnr.mean((-2, -1)).flatten() - schedule.logsnr).abs().max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    shared.train_settings(parser)
    parser.add_argument('--logsnr-strength', type=float, default=2.)
    args = parser.parse_args()
    gate, model, text = shared.setup(args, parser)
    codec_report = json.loads((args.cache / 'rate.json').read_text())
    schedule = SpatialSchedule(model.alphas_cumprod, args.logsnr_strength)
    timesteps, alphas = shared.global_schedule(model, args.steps)
    schedule_checks = {}
    for name in rate.TEST:
        item = torch.load(args.cache / 'test' / name / 'conditions.pt', map_location='cpu', weights_only=True)
        grid = maps(item['native_entropy'], item['native_hint'], 'entropy')
        shuffled = maps(item['native_entropy'], item['native_hint'], 'shuffled')
        torch.testing.assert_close(grid.flatten().sort().values, shuffled.flatten().sort().values, rtol=0, atol=0)
        schedule_checks[name] = verify_schedule(SpatialSchedule(schedule.alphas.cpu(), args.logsnr_strength), grid)
        zero = torch.zeros_like(grid)
        global_alpha, _, _, _ = schedule.parameters(torch.tensor(timesteps, device=model.device), zero.to(model.device))
        torch.testing.assert_close(global_alpha[:, 0, 0, 0], alphas, rtol=1e-6, atol=1e-8)
    rate.save_json(args.output / 'schedule_checks.json', schedule_checks)

    def training_batch(item, arm, timestep, device):
        hint = item['native_hint'].to(device)
        alpha, features, _, _ = schedule.parameters(timestep, maps(item['native_entropy'], hint, arm))
        return hint, features, alpha

    adapters = shared.fit(model, args, ARMS, 5, training_batch, shared.predict, text)

    def reconstruct(item, label, seed, conditioning):
        arm, state = label.split('_')
        hint = item['native_hint']
        grid = maps(item['native_entropy'], hint, arm)
        alphas, features, _, _ = schedule.parameters(torch.tensor(timesteps, device=model.device), grid)
        profile = [(alpha[None], feature[None]) for alpha, feature in zip(alphas, features)]
        adapter = adapters[arm] if state == 'tuned' else None
        return shared.sample(model, timesteps, profile, hint, conditioning, seed, adapter)

    def metadata(name):
        entry = codec_report['test'][name]
        h, w = rate.load_pixels(args.images, name).shape[:2]
        return {'native_sha256': entry['native_sha256'], 'native_bytes': entry['native_bytes'],
                'bpp': 8 * entry['native_bytes'] / (h * w)}

    labels = [f'{arm}_{state}' for state in ('frozen', 'tuned') for arm in ARMS]
    rows = shared.evaluate_images(args, model, gate, text, labels, reconstruct, metadata)
    pairs = [(f'entropy_{state}', f'{control}_{state}') for state in ('frozen', 'tuned')
             for control in ('global', 'shuffled')]
    pairs.extend((f'{arm}_tuned', f'{arm}_frozen') for arm in ARMS)
    summary = shared.summary_metrics(rows, pairs)
    summary['checks'] = schedule_checks
    summary['timesteps'] = timesteps
    summary['logsnr_strength'] = args.logsnr_strength
    summary['extra_stream_bytes'] = 0
    summary['updates_per_arm'] = args.updates
    summary['eval_seeds'] = args.eval_seeds
    summary['mean_bpp'] = sum(row['bpp'] for row in rows) / len(rows)
    rate.save_json(args.output / 'summary.json', summary)


if __name__ == '__main__':
    main()
