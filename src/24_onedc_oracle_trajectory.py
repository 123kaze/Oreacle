#!/usr/bin/env python3
"""独立的 OneDC Oracle 轨迹实验：余弦步长、真实文件重评分、保留最佳量化图。"""

import importlib.util
import json
from pathlib import Path
import shutil
import sys

import torch


spec = importlib.util.spec_from_file_location('free23', Path(__file__).with_name('23_onedc_free_allocation.py'))
if spec is None or spec.loader is None:
    raise ImportError('缺少第 23 阶段')
free = importlib.util.module_from_spec(spec)
spec.loader.exec_module(free)
END_LR = .002
STRIDE = 4


def optimize_map(exp, restart):
    args = exp.args
    seed = args.seed + restart * 10000 + int(exp.name[:4])
    torch.manual_seed(seed)
    u = torch.zeros((1, 1, *exp.source[1][0].shape[-2:]), device=exp.ref.device)
    if restart:
        u.normal_(std=.04)
    u.requires_grad_()
    optimizer = torch.optim.Adam([u], lr=args.oracle_lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.oracle_steps - 1, eta_min=END_LR)
    trajectory, history = [], []
    for index in range(args.oracle_steps):
        # 目标是在更新前的 u 上计算的；保存同一时刻的参数，防止偏移一步。
        trajectory.append(u.detach().clone())
        optimizer.zero_grad(set_to_none=True)
        loss, row = free.objective(args, exp.model, exp.metrics, exp.lut, exp.ref, exp.source, 'oracle', u,
                                   diagnostic=index in (0, args.oracle_steps - 1))
        row.update(updates=index, lr=optimizer.param_groups[0]['lr'],
                   perception=args.lpips_weight * row['lpips_alex'] + args.dists_weight * row['dists'])
        history.append(row)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([u], 1., error_if_nonfinite=True)
        optimizer.step()
        if index + 1 < args.oracle_steps:
            schedule.step()
        with torch.no_grad():
            u.clamp_(-1.5, 1.5)
    trajectory.append(u.detach().clone())
    min_loss = min(range(len(history)), key=lambda i: history[i]['loss'])
    min_perceptual = min(range(len(history)), key=lambda i: history[i]['perception'])
    # 不把随机松弛率项的极小值当作真实码率。纳入两个轨迹极小点和固定间隔候选，
    # 包括初值及最后一次更新后的图；所有候选都重新熵编码、匹配字节并解码评分。
    candidates = sorted({0, min_loss, min_perceptual, args.oracle_steps, *range(STRIDE, args.oracle_steps, STRIDE)})
    label = f'oracle_{restart}'
    scored = []
    for index in candidates:
        row = exp.match(f'{label}_u{index:02}', 'oracle', trajectory[index])
        row['updates'] = index
        row['perception'] = args.lpips_weight * row['lpips'] + args.dists_weight * row['dists']
        scored.append(row)
    best = min(scored, key=lambda r: (max(0, abs(r['byte_error']) - args.byte_tolerance),
                                      r['perception'], abs(r['byte_error']), r['updates']))
    for suffix in ('.npy', '.oq03', '.png'):
        shutil.copyfile(exp.out / f"{label}_u{best['updates']:02}{suffix}", exp.out / (label + suffix))
    free.base.save_json(exp.out / (label + '.json'), {
        'seed': seed, 'history': history, 'min_loss_updates': min_loss, 'min_perceptual_updates': min_perceptual,
        'selected_updates': best['updates'], 'matched': scored, 'terminal': scored[-1],
    })
    print(f"{exp.name} 起点 {restart}：选中更新 {best['updates']}/{args.oracle_steps}，"
          f"真实字节 {best['actual_bytes']}，LPIPS {best['lpips']:.6f}，DISTS {best['dists']:.6f}", flush=True)
    return best


def main():
    if len(sys.argv) < 2 or sys.argv[1] != 'oracle':
        raise SystemExit('本阶段仅接受 oracle；筛选通过后用 23 的 heads 读取此结果')
    if any(arg.split('=')[0] in ('--oracle-steps', '--oracle-lr') for arg in sys.argv):
        raise SystemExit('本阶段固定使用 36 步、0.01 到 0.002 的余弦学习率')
    sys.argv.extend(['--oracle-steps', '36', '--oracle-lr', '.01'])
    # 只替换当前独立进程内的优化器，不修改旧阶段或其筛选规则。
    free.optimize_map = optimize_map
    free.main()
    out = Path(sys.argv[sys.argv.index('--output') + 1])
    rows = []
    for name in free.ORACLE_IMAGES:
        folder = out / Path(name).stem
        row = json.loads((folder / 'result.json').read_text())
        logs = [json.loads((folder / f'oracle_{i}.json').read_text()) for i in range(len(row['restarts']))]
        finals = [log['terminal'] for log in logs]
        summary = json.loads((out / 'config.json').read_text())
        tolerance = summary['byte_tolerance']
        row['last'] = min(finals, key=lambda r: (max(0, abs(r['byte_error']) - tolerance), r['perception'], abs(r['byte_error'])))
        row['zero_start'] = row['restarts'][0]
        row['zero_last'] = finals[0]
        rows.append(row)
    pairs = [('oracle', 'last'), ('last', 'native'), ('zero_start', 'native'), ('zero_last', 'native')]
    free.base.save_json(out / 'trajectory.json', {
        'schedule': 'cosine', 'end_lr': END_LR, 'stride': STRIDE,
        'selected_updates': {r['image']: r['oracle']['updates'] for r in rows},
        'paired': {f'{a}__{b}': free.paired(rows, a, b, tolerance) for a, b in pairs},
    })


if __name__ == '__main__':
    main()
