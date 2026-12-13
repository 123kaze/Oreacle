#!/usr/bin/env python3
"""第 27 阶段：修复第 23 阶段预测头训练超参/打乱缺陷，支持 /64 (8×8) 平滑与 /16 (32×32) 双网格对比。

相比 23_onedc_free_allocation.py 的四项定点修正：
1. 修复 lr=3e-5 + 200 步 + 末层零初始化陷入 bfloat16 死区（|offset| < 0.0056 全舍入为 delta=1.0）的问题：
   默认 lr=1.5e-3 并配套 CosineAnnealingLR (eta_min=0.1*lr)，让预测头在 1 个 DIV2K epoch 内真正离开零点。
2. 修复 shuffle_z 在所有 512×512 图像上共用同一个固定置换 (seed=23064) 的问题：
   改为基于解码端可见特征 z 的 SHA-256 哈希做逐图确定性置换，且保持严格回环比特一致。
3. 支持 --head-grid {8,32}：8 对应第 26 阶段验证通过的 /64 平滑网格（双线性上采样至 /16），32 对应原版 /16 网格，
   两种网格下四组预测头参数量严格一致（13,953）。
4. 记录 max_abs_log2_step 与 bf16_active_frac（delta != 1.0 的比例），实时确认步长图已脱离 bfloat16 死区。
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
from torch.nn import functional as F


spec = importlib.util.spec_from_file_location('free23', Path(__file__).with_name('23_onedc_free_allocation.py'))
if spec is None or spec.loader is None:
    raise ImportError('缺少第 23 阶段脚本 23_onedc_free_allocation.py')
free = importlib.util.module_from_spec(spec)
spec.loader.exec_module(free)
prev, fit, base = free.prev, free.fit, free.base


def shuffle_z_per_image(z):
    """按每张图解码端可见的 z 字节做确定性 SHA-256 空间置换，避免跨图共享固定排列。"""
    batch, _channels, height, width = z.shape
    cells = height * width
    flat = z.flatten(2)
    shuffled = []
    for idx in range(batch):
        sample = flat[idx]
        raw_bytes = sample.detach().float().cpu().contiguous().numpy().astype('<f4', copy=False).tobytes()
        digest = hashlib.sha256(raw_bytes).digest()
        rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], 'big'))
        perm = torch.randperm(cells, generator=rng).to(z.device)
        shuffled.append(sample.index_select(1, perm))
    return torch.stack(shuffled, dim=0).reshape_as(z)


class FreeHeadV2(prev.StepHead):
    def __init__(self, semantic_channels, width=32, grid=8):
        super().__init__(semantic_channels, width=width)
        if grid not in (8, 32):
            raise ValueError(f'仅支持 grid=8 或 32，收到: {grid}')
        self.grid = grid
        self.last_stats = {'max_abs_log2_step': 0.0, 'bf16_active_frac': 0.0}

    def forward(self, h, z, mode):
        if mode == 'z':
            h = torch.zeros_like(h)
        elif mode == 'h':
            z = torch.zeros_like(z)
        elif mode == 'h_shuffled_z':
            z = shuffle_z_per_image(z)
        elif mode != 'hz':
            raise ValueError(mode)
        with torch.autocast(device_type=z.device.type, enabled=False):
            features = self.semantic(z.detach().float())
            if self.grid == 8:
                target_hw = h.shape[-2:]
                h_grid = F.adaptive_avg_pool2d(h.float(), z.shape[-2:])
                raw = torch.tanh(self.fusion(torch.cat((h_grid, features), dim=1)))
                coarse = .5 * (raw - raw.mean(dim=(-2, -1), keepdim=True))
                offset = F.interpolate(coarse, size=target_hw, mode='bilinear', align_corners=False)
                offset = offset - offset.mean(dim=(-2, -1), keepdim=True)
            else:
                features = F.interpolate(features, size=h.shape[-2:], mode='bilinear', align_corners=False)
                raw = torch.tanh(self.fusion(torch.cat((h.float(), features), dim=1)))
                offset = .5 * (raw - raw.mean(dim=(-2, -1), keepdim=True))
            with torch.no_grad():
                self.last_stats = {
                    'max_abs_log2_step': float(offset.abs().max()),
                    'bf16_active_frac': float((torch.exp2(offset).to(torch.bfloat16) != 1.0).float().mean()),
                }
            return offset


def run_heads_v2(args, prepared):
    from safetensors.torch import load_file, save_file

    splits, model, device, metrics, lut, _ = prepared
    heads = {}
    total_crops = args.updates * args.accumulation
    plan = fit.choose_crops(splits['train'], args.crop_size, total_crops, args.seed)
    base.save_json(args.output / 'plan.json', [[r['name'], x, y] for r, x, y in plan])
    seen = set()
    first = free.ImageExperiment(args, model, device, metrics, lut, splits['calibration'][0])
    semantic_channels = model.codec_model.hyper_dec.feat_in[0].out_channels

    for mode in free.HEADS:
        torch.manual_seed(args.seed)
        head = FreeHeadV2(semantic_channels, grid=args.head_grid).to(device)
        check = first.check_initial(mode, head)
        if check['proxy_std'] <= 0:
            raise RuntimeError('零初始化误关闭了熵输入')
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.updates), eta_min=args.lr * args.min_lr_ratio)
        history = []
        optimizer.zero_grad(set_to_none=True)
        for i, item in enumerate(plan):
            torch.manual_seed(args.seed + i + 1)
            ref = fit.train_tensor(item, args.crop_size, device, seen)
            source = free.source_for(model, ref, args.seed + i + 1)
            is_diag = (i % args.log_every == 0) or (i == total_crops - 1)
            loss, row = free.objective(args, model, metrics, lut, ref, source, mode, head, diagnostic=is_diag)
            row.update(head.last_stats)
            row['lr'] = float(optimizer.param_groups[0]['lr'])
            (loss / args.accumulation).backward()
            if (i + 1) % args.accumulation == 0:
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            history.append(row)
            if is_diag:
                print(f'grid{args.head_grid} {mode} {i + 1}/{total_crops}', row, flush=True)
        path = args.output / f'{mode}.safetensors'
        save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, path)
        head.load_state_dict(load_file(path), strict=True)
        heads[mode] = head.eval()
        base.save_json(args.output / f'{mode}.json', {
            'initial': check,
            'head_grid': args.head_grid,
            'shuffle_mode': 'per_image_sha256_z',
            'history': history,
            'parameters': sum(p.numel() for p in head.parameters()),
            'sha256': base.sha256(path),
        })
    free.run_eval(args, prepared, heads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--oracle-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=1.8)
    parser.add_argument('--head-grid', type=int, choices=(8, 32), default=8)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--pix-weight', type=float, default=0.)
    parser.add_argument('--lpips-weight', type=float, default=1.)
    parser.add_argument('--dists-weight', type=float, default=.5)
    parser.add_argument('--rate-weight', type=float)
    parser.add_argument('--crop-size', type=int, choices=(256, 512), default=512)
    parser.add_argument('--lr', type=float, default=1.5e-3)
    parser.add_argument('--min-lr-ratio', type=float, default=0.1)
    parser.add_argument('--updates', type=int, default=200)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--log-every', type=int, default=100)
    args = parser.parse_args()
    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if (args.output.exists() or min(args.updates, args.accumulation, args.log_every) < 1
            or args.byte_tolerance < 0 or not 0 < args.lr < 1 or not 0 < args.min_lr_ratio <= 1
            or not all(0 <= v < 100 for v in (args.pix_weight, args.lpips_weight, args.dists_weight, args.rate_weight))):
        parser.error('输出已存在或实验参数不合法')
    oracle = json.loads((args.oracle_dir / 'summary.json').read_text())
    recipe = json.loads((args.oracle_dir / 'config.json').read_text())
    if (not oracle['continue_to_heads'] or recipe['checkpoint_lambda'] != args.checkpoint_lambda
            or recipe['manifest_sha256'] != base.sha256(args.manifest)):
        parser.error('必须由同一档位和划分通过 Oracle 筛选才能训练预测头')
    prepared = free.prepare(args)
    args.output.mkdir(parents=True, exist_ok=False)
    base.save_json(args.output / 'config.json', {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'manifest_sha256': base.sha256(args.manifest),
        'weights': prepared[-1],
        'initial_scale_q8': 0,
        'beta_q8': 0,
        'train_adapter': False,
        'train_step_head': True,
        'shuffle_mode': 'per_image_sha256_z',
        'lr_schedule': f'cosine({args.lr}->{args.lr * args.min_lr_ratio})',
        'device': torch.cuda.get_device_name(),
        'objective': 'L1 + LPIPS-Alex + DISTS + relaxed y rate',
    })
    run_heads_v2(args, prepared)


if __name__ == '__main__':
    main()
