#!/usr/bin/env python3
"""第 30 阶段：真实 0/2/9 字节协议及 HZ 固定增益、固定标准差双组续训。"""

import argparse
import importlib.util
import json
import math
from pathlib import Path
import statistics
import struct
import tempfile

import torch
from torch import nn


spec = importlib.util.spec_from_file_location('heads27', Path(__file__).with_name('27_onedc_free_heads_v2.py'))
if spec is None or spec.loader is None:
    raise ImportError('缺少第 27 阶段')
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
free, fit, base = v2.free, v2.fit, v2.base
SCALE = struct.Struct('>h')
START = 200
END = 1200
BLOCK = 200
ARMS = ('gain8', 'std0228')
TARGET = .0228
EPS = 1e-12
METRICS = ('actual_bytes', 'bpp', 'lpips', 'dists', 'ms_ssim', 'psnr_db', 'y_bytes', 'z_bytes', 'header_bytes')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    # 完成标志只在文件全部落盘后可见。
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', delete=False) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
    Path(f.name).replace(path)


def transform(x, method):
    x = x.float()
    if method == 'std0228':
        x = free.centered(x)
        # 在最终 /16 网格上按每张图的总体标准差归一化，常数方向产生零调制。
        rms = (x.square().mean((-2, -1), keepdim=True) + EPS).sqrt()
        return TARGET * x / rms
    if method == 'gain8':
        return free.centered((8 * x).clamp(-.5, .5))
    if method in ('alpha1', 'alpha8'):
        # 30A 严格沿用第 29 阶段的截断范围。
        return free.centered((int(method[-1]) * x).clamp(-1., 1.))
    raise ValueError(method)


class HZ(nn.Module):
    def __init__(self, head, method):
        super().__init__()
        self.head = head
        self.method = method
        self.stats = {}

    def forward(self, h, z, mode):
        if mode != 'hz':
            raise ValueError(mode)
        x = self.head(h, z, mode)
        out = transform(x, self.method)
        with torch.no_grad():
            self.stats = {'raw_std': float(x.std(unbiased=False)), 'offset_std': float(out.std(unbiased=False)),
                          'offset_max_abs': float(out.abs().max()),
                          'active_s0': float((torch.exp2(out.float()).bfloat16() != 1).float().mean())}
        return out


def pack(mode, scale, body, overhead):
    if overhead == 0 and scale == 0:
        return body
    if overhead == 2:
        return SCALE.pack(scale) + body
    if overhead == 9:
        return free.pack(mode, scale, body)
    raise ValueError('0B 要求全局尺度为零，其他协议仅支持 2B 或 9B')


def unpack(data, mode, overhead):
    # 对于 0B/2B，模型与工作模式是预先约定的协议配置，不读取编码器状态。
    if len(data) < overhead + 16:
        raise ValueError('文件长度不足')
    if overhead == 0:
        return 0, data
    if overhead == 2:
        return SCALE.unpack_from(data)[0], data[2:]
    if overhead == 9:
        actual, scale, body = free.unpack(data)
        if actual != mode:
            raise ValueError('协议模式不一致')
        return scale, body
    raise ValueError(overhead)


@torch.no_grad()
def decode_file(model, lut, path, head, overhead):
    # 只依赖落盘文件、共享模型和协议；每次重新从已解码 z 获得 H 和语义图。
    mode = 'uniform' if head is None else 'hz'
    scale, body = unpack(path.read_bytes(), mode, overhead)
    allocation = free.Allocation(model.codec_model, lut, mode, head, scale)
    with allocation.attach():
        rgb = model.decode(stream=body)
    return rgb, allocation.prior.trace, body, scale


def fraction_changed(a, b):
    return sum(int((x != y).sum()) for x, y in zip(a, b, strict=True)) / sum(x.numel() for x in a)


@torch.no_grad()
def measure(exp, label, head, overhead):
    mode = 'uniform' if head is None else 'hz'

    def encode(scale):
        oq, trace = exp.encode(mode, head, scale)
        return pack(mode, scale, oq[free.HEADER.size:], overhead), trace

    if overhead:
        scale, (expected,), trials = free.rate.match_bytes(lambda s: encode(s)[:1], exp.target)
        data, trace = encode(scale)
        if expected != data:
            raise RuntimeError('重复编码结果不一致')
    else:
        scale, trials = 0, 1
        data, trace = encode(0)
    path = exp.out / (label + '.bin')
    path.write_bytes(data)
    rgb, decoded, body, parsed = decode_file(exp.model, exp.lut, path, head, overhead)
    free.rate.verify_trace(trace, decoded)
    if parsed != scale or not torch.isfinite(rgb).all():
        raise RuntimeError('尺度回读或解码失败')
    row = exp.score(rgb, body, overhead)
    if path.stat().st_size != row['actual_bytes']:
        raise RuntimeError('码流尺寸不符')
    if head is None and overhead == 0:
        if data != exp.native or not torch.equal(rgb, exp.native_rgb):
            raise RuntimeError('Uniform 0B 未复现原版')
    # 逐图同尺度的 Uniform 对照用于分离全局搜索与空间变化，不用 delta != 1 代替。
    ref = trace if head is None else exp.encode('uniform', None, scale)[1]
    delta = trace['delta'].float()
    row.update(scale_q8=scale, trials=trials, sha256=base.sha256(path), overhead=overhead,
               roundtrip_exact=True, delta_min=float(delta.min()), delta_max=float(delta.max()),
               effective_std=float(delta.log2().std(unbiased=False)), levels=int(delta.unique().numel()),
               active=float((delta != ref['delta'].float()).float().mean()),
               symbol_change=fraction_changed(trace['symbols'], ref['symbols']),
               index_change=fraction_changed(trace['indexes'], ref['indexes']),
               **(head.stats if head is not None else {}))
    fit.save_prediction(rgb, exp.out, label + '.png', 512, 512)
    return row


def paired(rows, left, right, tolerance):
    # 固定尺度组报告全体数据，不将结果称为逐图等码率。
    result = free.paired(rows, left, right, math.inf if tolerance is None else tolerance)
    matched = [r for r in rows if r['image'] not in result['excluded']]
    if matched:
        for key in ('dists', 'actual_bytes'):
            result[f'relative_{key}_gain'] = 1 - (sum(r[left][key] for r in matched) /
                                                     sum(r[right][key] for r in matched))
    return result


def report(rows, labels, tolerance):
    means = {}
    comparisons = {}
    for label in ['native', *labels]:
        names = METRICS if label == 'native' else (*METRICS, 'levels', 'active', 'symbol_change', 'index_change',
                                                    'effective_std', 'raw_std', 'offset_std', 'active_s0')
        means[label] = {key: statistics.mean(r[label][key] for r in rows) for key in names if key in rows[0][label]}
    for label in labels:
        overhead = rows[0][label]['overhead']
        refs = ['native']
        if not label.startswith('uniform') and f'uniform_{overhead}' in labels:
            refs.append(f'uniform_{overhead}')
        if label.startswith('std0228'):
            refs.append('gain8_' + str(overhead))
        for ref in refs:
            pair = {'all': paired(rows, label, ref, None)}
            if overhead:
                pair['matched'] = paired(rows, label, ref, tolerance)
            comparisons[f'{label}__{ref}'] = pair
    return {'means': means, 'paired': comparisons, 'rows': rows}


def evaluate(args, prepared, folder, heads, protocols):
    if (folder / 'summary.json').exists():
        return read(folder / 'summary.json')
    folder.mkdir(exist_ok=True)
    run_args = argparse.Namespace(**vars(args))
    run_args.output = folder
    splits, model, device, metrics, lut, _ = prepared
    rows = []
    labels = {f'{name}_{size}': (name, size) for name, sizes in protocols.items() for size in sizes}
    for record in splits['calibration']:
        if record['name'] not in free.HEAD_IMAGES:
            continue
        dest = folder / Path(record['name']).stem
        if (dest / 'result.json').exists():
            rows.append(read(dest / 'result.json'))
            continue
        if dest.exists():
            dest.rename(Path(tempfile.mkdtemp(prefix='partial-', dir=folder)) / dest.name)
        exp = free.ImageExperiment(run_args, model, device, metrics, lut, record)
        row = {'image': exp.name, 'native': exp.native_row}
        for label, (name, size) in labels.items():
            row[label] = measure(exp, label, None if name == 'uniform' else heads[name], size)
        save(dest / 'result.json', row)
        rows.append(row)
        print('eval', folder.name, exp.name, len(rows), flush=True)
    if tuple(r['image'] for r in rows) != free.HEAD_IMAGES:
        raise RuntimeError('开发验证集不完整')
    summary = report(rows, labels, args.byte_tolerance)
    save(folder / 'summary.json', summary)
    print(folder.name, json.dumps(summary['means']), flush=True)
    return summary


def new_head(prepared, path):
    from safetensors.torch import load_file
    channels = prepared[1].codec_model.hyper_dec.feat_in[0].out_channels
    head = v2.FreeHeadV2(channels, grid=8).to(prepared[2])
    head.load_state_dict(load_file(path), strict=True)
    if sum(p.numel() for p in head.parameters()) != 13953:
        raise ValueError('预测头参数不符')
    return head


def train_block(args, prepared, plan, method, step, seen):
    from safetensors.torch import save_file
    _, model, device, metrics, lut, _ = prepared
    folder = args.output / f'step{step}' / method
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'hz.safetensors'
    if (folder / 'train.json').exists():
        if read(folder / 'train.json')['sha256'] != base.sha256(path):
            raise RuntimeError('检查点哈希不一致')
        return path
    prev = args.output / f'step{step - BLOCK}' / method
    head = new_head(prepared, args.initial if step == START + BLOCK else prev / 'hz.safetensors')
    net = HZ(head, method).train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=END - START - 1, eta_min=args.min_lr)
    if step > START + BLOCK:
        state = torch.load(prev / 'state.pt', map_location='cpu', weights_only=True)
        if state['step'] != step - BLOCK or state['method'] != method:
            raise RuntimeError('错误的续训状态')
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['scheduler'])
    optimizer.zero_grad(set_to_none=True)
    history = []
    for update in range(step - BLOCK, step):
        for j in range(args.accumulation):
            i = update * args.accumulation + j
            seed = args.seed + i + 1
            torch.manual_seed(seed)
            ref = fit.train_tensor(plan[i], args.crop_size, device, seen)
            source = free.source_for(model, ref, seed)
            loss, row = free.objective(args, model, metrics, lut, ref, source, 'hz', net,
                                       diagnostic=j == 0 and update % 50 == 0)
            row.update(net.stats, update=update + 1, crop=i, lr=optimizer.param_groups[0]['lr'])
            (loss / args.accumulation).backward()
            history.append(row)
            del loss, source, ref
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        row['grad_norm'] = float(norm)
        optimizer.step()
        if update + 1 < END:
            schedule.step()
        optimizer.zero_grad(set_to_none=True)
        if (update + 1) % 25 == 0 or update == step - BLOCK:
            print('train', method, update + 1, {k: row[k] for k in ('lr', 'loss', 'offset_std', 'active_s0', 'grad_norm')}, flush=True)
    if not any(r.get('grad_norm', 0) > 0 for r in history):
        raise RuntimeError('整段训练没有有效梯度')
    save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, folder / 'pending.safetensors')
    (folder / 'pending.safetensors').replace(path)
    torch.save({'step': step, 'method': method, 'optimizer': optimizer.state_dict(),
                'scheduler': schedule.state_dict()}, folder / 'pending.pt')
    (folder / 'pending.pt').replace(folder / 'state.pt')
    save(folder / 'train.json', {'step': step, 'sha256': base.sha256(path), 'history': history})
    return path


def self_test():
    torch.manual_seed(231)
    body = bytes(range(64))
    for mode in ('hz', 'uniform'):
        for size in (0, 2, 9):
            for scale in ((0,) if size == 0 else (-160, -1, 0, 1, 160)):
                data = pack(mode, scale, body, size)
                assert len(data) == len(body) + size and unpack(data, mode, size) == (scale, body)
    try:
        pack('hz', 1, body, 0)
        raise AssertionError('不允许 0B 协议隐传尺度')
    except ValueError:
        pass
    h, z = torch.randn(1, 1, 32, 32), torch.randn(1, 128, 8, 8)
    for method in ARMS:
        net = HZ(v2.FreeHeadV2(128, grid=8), method)
        assert torch.count_nonzero(net(h, z, 'hz')) == 0
        nn.init.normal_(net.head.fusion[-1].weight, std=.01)
        y = net(h, z, 'hz')
        assert abs(float(y.detach().mean())) < 1e-6
        if method == 'std0228':
            assert abs(net.stats['offset_std'] - TARGET) < 1e-6
        (y * torch.randn_like(y)).mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        assert net.head.fusion[-1].weight.grad.abs().max() > 0
    print('协议、零调制、幅度和梯度自测通过')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('self-test', 'run', 'resume'))
    parser.add_argument('--initial-dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--until', type=int, choices=range(START, END + 1, BLOCK), default=END)
    cli = parser.parse_args()
    if cli.action == 'self-test':
        self_test()
        return
    if not cli.initial_dir or not cli.output:
        parser.error('请提供第 27 阶段目录和输出目录')
    initial = cli.initial_dir / 'hz.safetensors'
    old = read(cli.initial_dir / 'config.json')
    expected = dict(checkpoint_lambda=1.8, head_grid=8, updates=START, crop_size=512, accumulation=4,
                    pix_weight=0., lpips_weight=1., dists_weight=.5, rate_weight=1.8, train_adapter=False)
    if any(old[k] != v for k, v in expected.items()) or base.sha256(initial) != read(cli.initial_dir / 'hz.json')['sha256']:
        raise ValueError('初始配置或权重与约定不符')
    paths = {k: Path(old[k]) for k in ('repo', 'unet_config', 'scheduler_config', 'vae', 'manifest', 'checkpoint_dir', 'iqa_packages')}
    args = argparse.Namespace(**paths, **expected, seed=old['seed'], initial=initial, output=cli.output,
                              byte_tolerance=8, lr=3e-4, min_lr=3e-5)
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'updates': END, 'initial_updates': START, 'initial_sha256': base.sha256(initial),
              'manifest_sha256': base.sha256(args.manifest), 'target_std': TARGET, 'arms': list(ARMS),
              'script_sha256': base.sha256(Path(__file__)), 'optimizer_reset_at_start': True}
    if config['manifest_sha256'] != old['manifest_sha256']:
        raise ValueError('数据划分变化')
    if cli.action == 'resume':
        if config != read(args.output / 'config.json'):
            raise ValueError('续训配置不一致')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        save(args.output / 'config.json', config)
    prepared = free.prepare(args)
    plan = fit.choose_crops(prepared[0]['train'], args.crop_size, END * args.accumulation, args.seed)
    crops = [[r['name'], x, y] for r, x, y in plan]
    if crops[:START * args.accumulation] != read(cli.initial_dir / 'plan.json'):
        raise ValueError('前 200 步裁块无法复现')
    if (args.output / 'plan.json').exists() and read(args.output / 'plan.json') != crops:
        raise ValueError('续训裁块计划变化')
    save(args.output / 'plan.json', crops)
    initial_head = new_head(prepared, initial).eval()
    heads = {k: HZ(initial_head, k).eval() for k in ('alpha1', 'alpha8')}
    evaluate(args, prepared, args.output / 'protocols', heads,
             {'uniform': (0, 2), 'alpha1': (0, 2), 'alpha8': (0, 2, 9)})
    seen = set()
    curve = []
    for step in range(START + BLOCK, cli.until + 1, BLOCK):
        weights = {k: train_block(args, prepared, plan, k, step, seen) for k in ARMS}
        heads = {k: HZ(new_head(prepared, path), k).eval() for k, path in weights.items()}
        summary = evaluate(args, prepared, args.output / f'step{step}' / 'eval', heads,
                           {name: (0, 2) for name in ('uniform', *ARMS)})
        curve.append({'step': step, 'means': summary['means'], 'paired': summary['paired']})
        save(args.output / 'curve.json', curve)
    if cli.until == END:
        save(args.output / 'complete.json', {'steps': [r['step'] for r in curve], 'arms': list(ARMS)})
    print('完成至', cli.until, flush=True)


if __name__ == '__main__':
    main()
