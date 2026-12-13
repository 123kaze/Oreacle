#!/usr/bin/env python3
"""在 /64 网格上优化 OneDC 量化图，与第 24 阶段的 /16 自由图做逐图配对。"""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F


spec = importlib.util.spec_from_file_location('trajectory24', Path(__file__).with_name('24_onedc_oracle_trajectory.py'))
if spec is None or spec.loader is None:
    raise ImportError('缺少第 24 阶段')
trajectory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trajectory)
free = trajectory.free
GRID = 8
SIDE = 32


def expand_grid(grid):
    # 在 log2 步长域插值。第 23 阶段的 Allocation 在插值后去均值，再叠加全局 Q8 偏移。
    if grid.shape != (1, 1, GRID, GRID):
        raise ValueError('只允许优化 8×8 个参数')
    return F.interpolate(grid, size=(SIDE, SIDE), mode='bilinear', align_corners=False)


def initial_grid(exp, restart):
    if exp.source[1][0].shape[-2:] != (SIDE, SIDE):
        raise ValueError('预期 512×512 校准图及 32×32 的 y 网格')
    seed = exp.args.seed + restart * 10000 + int(exp.name[:4])
    torch.manual_seed(seed)
    # 随机起点与第 24 阶段消耗相同数量的随机数，避免影响后续松弛率噪声。
    sample = torch.zeros(1, 1, SIDE, SIDE, device=exp.ref.device)
    if restart:
        sample.normal_(std=.04)
    stride = SIDE // GRID
    return seed, sample[:, :, ::stride, ::stride].contiguous().requires_grad_()


def optimize_grid(exp, restart):
    args = exp.args
    seed, grid = initial_grid(exp, restart)
    optimizer = torch.optim.Adam([grid], lr=args.oracle_lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.oracle_steps - 1, eta_min=trajectory.END_LR)
    states, history = [], []
    for index in range(args.oracle_steps):
        states.append(grid.detach().clone())
        optimizer.zero_grad(set_to_none=True)
        # 直接对 64 个参数反传。第 23 阶段的分项诊断梯度针对传入的 32×32 图。
        loss, row = free.objective(args, exp.model, exp.metrics, exp.lut, exp.ref, exp.source,
                                   'oracle', expand_grid(grid), diagnostic=index in (0, args.oracle_steps - 1))
        loss.backward()
        if grid.grad is None:
            raise RuntimeError('插值梯度未传到低分辨率网格')
        norm = torch.nn.utils.clip_grad_norm_([grid], 1., error_if_nonfinite=True)
        row.update(updates=index, lr=optimizer.param_groups[0]['lr'], grid_grad_norm=float(norm),
                   perception=args.lpips_weight * row['lpips_alex'] + args.dists_weight * row['dists'])
        history.append(row)
        optimizer.step()
        if index + 1 < args.oracle_steps:
            schedule.step()
        with torch.no_grad():
            grid.clamp_(-1.5, 1.5)
    states.append(grid.detach().clone())
    min_loss = min(range(len(history)), key=lambda i: history[i]['loss'])
    min_perceptual = min(range(len(history)), key=lambda i: history[i]['perception'])
    candidates = sorted({0, min_loss, min_perceptual, args.oracle_steps,
                         *range(trajectory.STRIDE, args.oracle_steps, trajectory.STRIDE)})
    label = f'oracle_{restart}'
    scored = []
    for index in candidates:
        name = f'{label}_u{index:02}'
        # 从磁盘上的小图恢复实际编码图。两种图都不计入码率，仅用于 Oracle 诊断。
        path = exp.out / f'{name}_grid.npy'
        np.save(path, states[index].cpu().numpy(), allow_pickle=False)
        saved = torch.from_numpy(np.load(path, allow_pickle=False)).to(grid.device)
        if not torch.equal(saved, states[index]):
            raise RuntimeError('低分辨率参数回读不一致')
        row = exp.match(name, 'oracle', expand_grid(saved))
        row.update(updates=index, perception=args.lpips_weight * row['lpips'] + args.dists_weight * row['dists'])
        scored.append(row)
    best = min(scored, key=lambda r: (max(0, abs(r['byte_error']) - args.byte_tolerance),
                                      r['perception'], abs(r['byte_error']), r['updates']))
    for suffix in ('_grid.npy', '.npy', '.oq03', '.png'):
        shutil.copyfile(exp.out / f"{label}_u{best['updates']:02}{suffix}", exp.out / (label + suffix))
    free.base.save_json(exp.out / (label + '.json'), {
        'seed': seed, 'history': history, 'min_loss_updates': min_loss, 'min_perceptual_updates': min_perceptual,
        'selected_updates': best['updates'], 'matched': scored, 'terminal': scored[-1],
    })
    print(exp.name, '8×8 起点', restart, '选中更新', best['updates'], '字节', best['actual_bytes'], flush=True)
    return best


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def compare(output, reference):
    config = read_json(output / 'config.json')
    previous = read_json(reference / 'config.json')
    for key in ('checkpoint_lambda', 'manifest_sha256', 'weights', 'seed', 'oracle_steps', 'oracle_lr', 'restarts',
                'pix_weight', 'lpips_weight', 'dists_weight', 'rate_weight', 'min_gain', 'byte_tolerance'):
        if config[key] != previous[key]:
            raise ValueError(f'与第 24 阶段的配置不一致: {key}')
    rows = []
    for name in free.ORACLE_IMAGES:
        a, b = (root / Path(name).stem for root in (output, reference))
        for filename in ('source.png', 'native.bin', 'native.png', 'uniform.oq03'):
            if free.base.sha256(a / filename) != free.base.sha256(b / filename):
                raise ValueError(f'{name} 的 {filename} 与第 24 阶段不一致')
        new, old = (read_json(folder / 'result.json') for folder in (a, b))
        if new['image'] != name or old['image'] != name:
            raise ValueError('图像顺序错误')
        rows.append({'image': name, 'smooth': new['oracle'], 'free': old['oracle'], 'native': new['native'],
                     'smooth_zero': new['restarts'][0], 'free_zero': old['restarts'][0]})
    pairs = [('smooth', 'free'), ('smooth_zero', 'free_zero'), ('smooth', 'native'), ('free', 'native')]
    report = {'grid': GRID, 'expanded': SIDE, 'mode': 'bilinear', 'align_corners': False,
              'uncharged_map': True, 'reference': str(reference), 'baselines_exact': True,
              'paired': {f'{a}__{b}': free.paired(rows, a, b, config['byte_tolerance']) for a, b in pairs}}
    free.base.save_json(output / 'grid_comparison.json', report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    parser.add_argument('--reference', type=Path, required=True, help='同档位第 24 阶段输出目录')
    parser.add_argument('--output', type=Path, required=True)
    if '-h' in sys.argv or '--help' in sys.argv:
        parser.print_help()
        print('其余参数沿用第 24 阶段的 oracle 命令。')
        return
    options, other = parser.parse_known_args()
    baseline = read_json(options.reference / 'trajectory.json')
    if (baseline['stride'], baseline['end_lr'], baseline['schedule']) != (trajectory.STRIDE, trajectory.END_LR, 'cosine'):
        parser.error('对照组轨迹设置不一致')
    # 复用第 24 阶段的原版校验、逐图评估、跨起点选择、终点对照和筛选条件。
    argv = [sys.argv[0], *other, '--output', str(options.output)]
    with patch.object(sys, 'argv', argv), patch.object(trajectory, 'optimize_map', optimize_grid), \
            patch.object(free, 'optimize_map', optimize_grid):
        trajectory.main()
    compare(options.output, options.reference)


if __name__ == '__main__':
    main()
