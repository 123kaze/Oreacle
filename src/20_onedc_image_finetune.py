#!/usr/bin/env python3
"""在 DIV2K 微调 OneDC 编码瓶颈和重建引导，按真实字节评估。"""

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn


spec = importlib.util.spec_from_file_location('onedc_rate19', Path(__file__).with_name('19_onedc_rate_matching.py'))
if spec is None or spec.loader is None:
    raise ImportError('无法加载 OneDC 实验第 19 阶段')
rate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rate)
base, spatial = rate.base, rate.spatial
splitter = rate.from_sibling('div2k_split16', '16_div2k_split.py')
LABELS = ('native', *(f'{arm}_{state}' for state in ('frozen', 'tuned') for arm in spatial.ARMS))


class Adaptation(nn.Module):
    """在 y 分析端与 /8 引导上学习残差，初始化与原模型一致。"""

    def __init__(self, channels, guide_channels=320):
        super().__init__()
        self.log_gain = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros_like(self.log_gain))
        self.guide = nn.Sequential(nn.Conv2d(guide_channels, 32, 1), nn.SiLU(), nn.Conv2d(32, guide_channels, 1))
        nn.init.zeros_(self.guide[-1].weight)
        nn.init.zeros_(self.guide[-1].bias)

    @contextmanager
    def attach(self, codec):
        def adapt_y(_layer, _inputs, y):
            return y * self.log_gain.exp().to(y.dtype) + self.bias.to(y.dtype)

        def adapt_guide(_layer, _inputs, guide):
            return guide + self.guide(guide.float()).to(guide.dtype)

        enc_hook = codec.enc.trans_coding.register_forward_hook(adapt_y)
        guide_hook = codec.dec.register_forward_hook(adapt_guide)
        try:
            yield
        finally:
            guide_hook.remove()
            enc_hook.remove()


def read_splits(path):
    record = json.loads(path.read_text())
    splits = record['splits']
    expected = {'train': splitter.TRAIN_NAMES, 'calibration': splitter.CALIBRATION_NAMES, 'test': splitter.TEST_NAMES}
    if record['protocol'] != 'DIV2K-HR-800-100/Kodak-24' or set(splits) != expected.keys():
        raise ValueError('需要第 16 阶段生成的隔离清单')
    hashes, paths = set(), set()
    for split, names in expected.items():
        if tuple(row['name'] for row in splits[split]) != names:
            raise ValueError(f'{split} 不符合官方划分')
        for row in splits[split]:
            path = Path(row['path']).resolve(strict=True)
            if path in paths or row['rgb_sha256'] in hashes:
                raise ValueError(f'切分清单包含重叠: {path}')
            paths.add(path)
            hashes.add(row['rgb_sha256'])
    return splits


def choose_crops(rows, side, updates, seed):
    rng = np.random.default_rng(seed)
    plan = []
    while len(plan) < updates:
        for i in rng.permutation(len(rows)):
            row = rows[i]
            x = int(rng.integers(row['width'] - side + 1))
            y = int(rng.integers(row['height'] - side + 1))
            plan.append((row, x, y))
            if len(plan) == updates:
                break
    return plan


def image_tensor(pixels, device):
    return torch.from_numpy(pixels).to(device).permute(2, 0, 1)[None].contiguous().float() / 127.5 - 1


def train_tensor(item, side, device, verified):
    row, x, y = item
    with Image.open(row['path']) as image:
        width, height = image.size
        if image.size != (row['width'], row['height']) or image.format != 'PNG':
            raise ValueError(f'训练图格式或尺寸与清单不一致: {row["name"]}')
        if row['name'] not in verified:
            image = image.convert('RGB')
            digest = hashlib.sha256(f'{width}x{height}:'.encode('ascii'))
            digest.update(image.tobytes())
            if digest.hexdigest() != row['rgb_sha256']:
                raise ValueError(f'训练图像素哈希与清单不一致: {row["name"]}')
            verified.add(row['name'])
        pixels = np.array(image.crop((x, y, x + side, y + side)).convert('RGB'))
    return image_tensor(pixels, device)


def calibration_steps(path, rows, weight):
    report = json.loads(path.read_text())
    allowed = {row['name'] for row in rows}
    images = [row['image'] for row in report['rows']]
    if (report['purpose'] != 'calibration_only' or report['trained'] or report['checkpoint'] != weight.name
            or not images or not set(images) <= allowed or len(images) != len(set(images))):
        raise ValueError('步长标定必须来自相同发布权重的 DIV2K 校准结果')
    return {arm: spatial.Step(arm, round(statistics.median(row['arms'][arm]['scale_q8'] for row in report['rows'])),
                              0 if arm == 'uniform' else report['beta_q8']) for arm in spatial.ARMS}


def train(args, splits):
    from safetensors.torch import save_file

    configs = calibration_steps(args.calibration, splits['calibration'], args.checkpoint_dir)
    if min(min(row['width'], row['height']) for row in splits['train']) < args.crop_size:
        raise ValueError('训练裁剪大于部分 DIV2K 图像')
    plan = choose_crops(splits['train'], args.crop_size, args.updates, args.seed)
    model, device = base.load_model(args)
    from losses.pixel_loss import SQ_Perceptual_loss

    codec = model.codec_model
    model.freeze_codec = model.freeze_codec_encoder = False
    # 编码器主干、条件先验、UNet 和 VAE 权重冻结，仍保留像素损失回到适配器的梯度。
    codec.train()
    loss_fn = SQ_Perceptual_loss(1.0, 1.0, args.rate_weight).to(device).eval().requires_grad_(False)
    dists_loss = None
    if args.dists_weight:
        from piq import DISTS

        dists_loss = DISTS().to(device).eval().requires_grad_(False)
    lut = spatial.entropy_lut(codec.gaussian_encoder)
    args.output.mkdir(parents=True, exist_ok=False)
    base.save_json(args.output / 'config.json', {
        'checkpoint': args.checkpoint_dir.name, 'calibration_sha256': base.sha256(args.calibration),
        'manifest_sha256': base.sha256(args.manifest), 'seed': args.seed, 'updates': args.updates,
        'crop_size': args.crop_size, 'lr': args.lr, 'rate_weight': args.rate_weight, 'dists_weight': args.dists_weight,
        'configs': {arm: vars(config) for arm, config in configs.items()},
        'crops': [[r['name'], x, y] for r, x, y in plan],
    })
    verified = set()
    for arm, config in configs.items():
        torch.manual_seed(args.seed)
        adapter = Adaptation(model.args.codec.bottleneck_ch).to(device)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
        history = []
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        quantizer = spatial.SpatialPrior(codec, config, lut)
        with adapter.attach(codec):
            for step, item in enumerate(plan, 1):
                torch.manual_seed(args.seed + step)
                src = train_tensor(item, args.crop_size, device, verified)
                optimizer.zero_grad(set_to_none=True)
                # 逐步撤掉 mock，避免调用记录留住之前批次的 GPU 张量。
                with quantizer.attach():
                    encoded, reconstructed = model(src)
                loss, parts = loss_fn(src, reconstructed, encoded['bpp_y'])
                if dists_loss is not None:
                    dists = dists_loss((src + 1) * .5, (reconstructed.clamp(-1, 1) + 1) * .5)
                    loss = loss + args.dists_weight * dists
                    parts.update(dists=dists, total_loss=loss)
                if step == 1:
                    (rate_grad,) = torch.autograd.grad(encoded['bpp_y'], adapter.log_gain, retain_graph=True)
                    if not torch.isfinite(rate_grad).all() or not rate_grad.abs().sum().item():
                        raise RuntimeError(f'{arm} 的可微率项未传回编码端')
                loss.backward()
                grads = {name: p.grad for name, p in adapter.named_parameters()}
                if (not torch.isfinite(loss) or any(g is None or not torch.isfinite(g).all() for g in grads.values())
                        or (step == 1 and not grads['log_gain'].abs().sum().item())
                        or (step == 1 and not grads['guide.2.weight'].abs().sum().item())):
                    raise RuntimeError(f'{arm} 第 {step} 步适配器梯度或损失无效')
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                row = {k: float(parts[k].detach()) for k in ('pix', 'lpips', 'bpp', 'total_loss')}
                if dists_loss is not None:
                    row['dists'] = float(dists.detach())
                row.update(step=step, image=item[0]['name'], hard_bpp_y=float(encoded['bpp_hard_y'].detach()))
                history.append(row)
                if step == 1 or step % 25 == 0 or step == args.updates:
                    print(json.dumps({'arm': arm, **row}), flush=True)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        save_file({k: v.detach().cpu().contiguous() for k, v in adapter.state_dict().items()}, args.output / f'{arm}.safetensors')
        base.save_json(args.output / f'{arm}.json', {
            'history': history, 'parameters': sum(p.numel() for p in adapter.parameters()),
            'elapsed_seconds': elapsed, 'seconds_per_update': elapsed / args.updates,
            'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved(device) / 2**20,
        })


def save_prediction(rgb, directory, name, h, w):
    if rgb.shape != (1, 3, h, w) or not torch.isfinite(rgb).all():
        raise ValueError(f'{name} RGB 重建无效')
    pixels = ((rgb[0].float().clamp(-1, 1) + 1) * 127.5 + .5).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(directory / name)


def spatial_symbol_cost(gaussian, trace):
    """按整数 CDF 和原生旁路规则计算 y 每格的符号成本。"""
    cdf, length, offset = gaussian.get_cdf_info()
    bits = np.zeros(trace['proxy'].shape[-2:], dtype=np.float64)
    escapes = 0
    for q, indexes in zip(trace['symbols'], trace['indexes'], strict=True):
        idx = indexes.to(device='cpu', dtype=torch.int64).numpy()
        q = q.clamp(-30000, 30000).to(device='cpu', dtype=torch.int64).numpy()
        value = q - offset[idx]
        sentinel = length[idx] - 2
        escape = (value < 0) | (value >= sentinel)
        symbol = np.where(escape, sentinel, value)
        p = (cdf[idx, symbol + 1] - cdf[idx, symbol]) / cdf[idx, length[idx] - 1]
        modeled_bits = -np.log2(p)
        raw = np.where(value < 0, -2 * value - 1, 2 * (value - sentinel))[escape]
        # 原生 rANS 每个旁路块为 2 bit。长度字段以 3 作为续写值。
        chunks = np.array([(int(v).bit_length() + 1) // 2 for v in raw], dtype=np.int64)
        modeled_bits[escape] += 2 * (chunks + 1 + chunks // 3)
        bits += modeled_bits.sum(axis=(0, 1))
        escapes += int(escape.sum())
    return bits, escapes


def spatial_groups(padded_rgb, entropy):
    gray = (padded_rgb.float() * padded_rgb.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
    dx = nn.functional.pad(gray.diff(dim=3).abs(), (0, 1, 0, 0))
    dy = nn.functional.pad(gray.diff(dim=2).abs(), (0, 0, 0, 1))
    edge = nn.functional.avg_pool2d(dx + dy, 16).cpu().numpy()[0, 0]
    groups = {}
    for name, values in (('entropy', entropy), ('coarse_edge', edge)):
        order = np.argsort(values.ravel(), kind='stable')
        n = len(order) // 4
        groups[f'{name}_low'] = order[:n]
        groups[f'{name}_high'] = order[-n:]
    return groups


@torch.no_grad()
def evaluate(args, splits):
    from safetensors.torch import load_file

    recipe = json.loads((args.adapters / 'config.json').read_text())
    if recipe['checkpoint'] != args.checkpoint_dir.name or recipe['manifest_sha256'] != base.sha256(args.manifest):
        raise ValueError('适配器与指定的发布权重或数据清单不一致')
    rows = splits[args.split]
    if args.split == 'calibration':
        selected = set(args.images)
        if not selected or not selected.issubset({r['name'] for r in rows}):
            raise ValueError('校准评估图必须来自 DIV2K validation')
        rows = [r for r in rows if r['name'] in selected]
    elif args.crop_size or args.images:
        raise ValueError('Kodak 测试固定使用全部 24 张整图')
    model, device = base.load_model(args)
    from modules.entropy.utils import get_padding_size

    codec = model.codec_model
    lut = spatial.entropy_lut(codec.gaussian_encoder)
    adapters = {}
    for arm in spatial.ARMS:
        adapter = Adaptation(model.args.codec.bottleneck_ch).to(device).eval()
        adapter.load_state_dict(load_file(args.adapters / f'{arm}.safetensors'), strict=True)
        adapters[arm] = adapter
    args.output.mkdir(parents=True, exist_ok=False)
    reference = args.output / 'reference'
    reference.mkdir()
    results = {label: [] for label in LABELS}
    for label in results:
        (args.output / label).mkdir()
    for row in rows:
        name = row['name']
        path = Path(row['path'])
        if splitter.fingerprint(path) != (row['width'], row['height'], row['rgb_sha256']):
            raise ValueError(f'评估图与隔离清单不一致: {name}')
        pixels = base.read_rgb(path)
        if args.crop_size:
            side = args.crop_size
            top, left = (pixels.shape[0] - side) // 2, (pixels.shape[1] - side) // 2
            if min(top, left) < 0:
                raise ValueError(f'裁剪大于原图: {name}')
            pixels = pixels[top:top + side, left:left + side].copy()
        h, w = pixels.shape[:2]
        Image.fromarray(pixels).save(reference / name)
        x = image_tensor(pixels, device)
        x = nn.functional.pad(x, get_padding_size(h, w, p=codec.ds), mode='replicate')
        torch.manual_seed(args.seed)
        source = model.vae_encode_image(x)
        with model.network_context_manager:
            native, _ = codec.encode(x, source, w, h)
        # 所有实验组以发布版文件的完整字节数为目标，量化头计入预算。
        target = len(native)

        def write_stream(label, stream):
            suffix = '.bin' if label == 'native' else '.oq01'
            file = args.output / label / (path.stem + suffix)
            file.write_bytes(stream)
            return file

        def record(label, file, rgb, timing, **details):
            save_prediction(rgb, file.parent, name, h, w)
            size = file.stat().st_size
            results[label].append({'image': name, 'actual_bytes': size, 'actual_bpp': 8 * size / (h * w),
                                   'stream_sha256': base.sha256(file), 'decode': timing, **details})

        file = write_stream('native', native)
        disk_native = file.read_bytes()
        rgb, timing = base.measure(device, lambda: model.decode(stream=disk_native))
        record('native', file, rgb, timing)
        rate_maps = {}
        for state in ('frozen', 'tuned'):
            for arm in spatial.ARMS:
                label = f'{arm}_{state}'
                adapter = adapters[arm].attach(codec) if state == 'tuned' else nullcontext()
                beta = recipe['configs'][arm]['beta_q8']
                with adapter:
                    with model.network_context_manager:
                        analysis = codec.enc(x, source)

                    def encode(scale):
                        config = spatial.Step(arm, scale, beta)
                        quantizer = spatial.SpatialPrior(codec, config, lut)
                        with patch.object(codec.enc, 'forward', return_value=analysis), quantizer.attach(), model.network_context_manager:
                            body, _ = codec.encode(x, source, w, h)
                        return config.pack(body), quantizer.trace

                    scale, (searched_stream,), trials = rate.match_bytes(lambda k: encode(k)[:1], target)
                    stream, trace = encode(scale)
                    if stream != searched_stream:
                        raise RuntimeError(f'{name}: 重复编码不一致')
                    if label == 'uniform_frozen':
                        unit = stream if scale == 0 else encode(0)[0]
                        if unit[spatial.HEADER.size:] != native:
                            raise RuntimeError(f'{name}: 单位步长不兼容发布版')
                    file = write_stream(label, stream)
                    disk_stream = file.read_bytes()
                    if disk_stream != stream:
                        raise RuntimeError(f'{file}: 落盘前后的码流不一致')
                    (rgb, decoded, _), timing = base.measure(device, lambda: rate.replay(model, disk_stream, lut))
                    rate.verify_trace(trace, decoded)
                if label == 'entropy_frozen':
                    groups = spatial_groups(x, trace['proxy'].numpy()[0, 0])
                bits, escapes = spatial_symbol_cost(codec.gaussian_encoder, trace)
                rate_maps[label] = bits
                record(label, file, rgb, timing, scale_q8=scale, target_bytes=target,
                       byte_error=len(stream) - target, search_trials=trials, roundtrip_exact=True,
                       modeled_y_bits=float(bits.sum()), escape_symbols=escapes)
        for label, bits in rate_maps.items():
            results[label][-1]['modeled_bits_per_cell'] = {key: float(bits.ravel()[idx].mean()) for key, idx in groups.items()}
        print(json.dumps({'image': name, 'bytes': {label: data[-1]['actual_bytes'] for label, data in results.items()}}), flush=True)
    for label, entries in results.items():
        base.save_json(args.output / label / 'baseline.json', {'seed': args.seed, 'split': args.split,
                       'checkpoint': args.checkpoint_dir.name, 'device': torch.cuda.get_device_name(device), 'rows': entries})


def score(args):
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for label in LABELS:
        dest = args.output / f'{label}.json'
        base.score(SimpleNamespace(baseline=args.decoded / label, reference=args.decoded / 'reference', output=dest))
        reports[label] = json.loads(dest.read_text())
    metric_keys = ('psnr_db', 'ms_ssim_rgb', 'lpips_alex', 'dists')
    comparisons = [(f'entropy_{state}', f'{arm}_{state}') for state in ('frozen', 'tuned') for arm in ('uniform', 'shuffled')]
    comparisons.extend((f'{arm}_tuned', f'{arm}_frozen') for arm in spatial.ARMS)
    comparisons.extend((f'{arm}_tuned', 'native') for arm in spatial.ARMS)
    rng = np.random.default_rng(231)
    pairs = {}
    for left, right in comparisons:
        deltas, rate_deltas, mismatches = [], [], []
        for a, b in zip(reports[left]['rows'], reports[right]['rows'], strict=True):
            if a['image'] != b['image']:
                raise ValueError('配对指标图像错位')
            if abs(a['actual_bytes'] - b['actual_bytes']) > args.byte_tolerance:
                mismatches.append(a['image'])
                continue
            deltas.append([a['metrics'][k] - b['metrics'][k] for k in metric_keys])
            if 'modeled_bits_per_cell' in a and 'modeled_bits_per_cell' in b:
                rate_deltas.append({k: a['modeled_bits_per_cell'][k] - b['modeled_bits_per_cell'][k]
                                    for k in a['modeled_bits_per_cell']})
        item = {'paired_images': len(deltas), 'total_images': len(reports[left]['rows']), 'byte_mismatches': mismatches}
        if deltas:
            data = np.asarray(deltas)
            boot = data[rng.integers(len(data), size=(10000, len(data)))].mean(axis=1)
            item['left_minus_right'] = {
                k: {'mean': float(data[:, i].mean()), 'ci95': np.quantile(boot[:, i], [.025, .975]).tolist(),
                    'wins': int((data[:, i] * (1 if i < 2 else -1) > 0).sum())}
                for i, k in enumerate(metric_keys)
            }
        if rate_deltas:
            item['mean_delta_modeled_bits_per_cell'] = {k: statistics.mean(d[k] for d in rate_deltas) for k in rate_deltas[0]}
        pairs[f'{left}__{right}'] = item
    base.save_json(args.output / 'summary.json', {'byte_tolerance': args.byte_tolerance, 'paired': pairs,
                   'mean_actual_bpp': {label: report['mean_actual_bpp'] for label, report in reports.items()},
                   'mean_metrics': {label: {k: statistics.mean(row['metrics'][k] for row in report['rows']) for k in metric_keys}
                                    for label, report in reports.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    fit, test, metrics = (actions.add_parser(name) for name in ('train', 'evaluate', 'score'))
    for sub in (fit, test):
        for name in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest', 'output'):
            sub.add_argument(f'--{name}', type=Path, required=True)
        sub.add_argument('--seed', type=int, default=231)
    fit.add_argument('--calibration', type=Path, required=True)
    fit.add_argument('--updates', type=int, default=800)
    fit.add_argument('--crop-size', type=int, default=256)
    fit.add_argument('--lr', type=float, default=1e-4)
    fit.add_argument('--rate-weight', type=float, default=4.6)
    fit.add_argument('--dists-weight', type=float, default=0.0)
    test.add_argument('--adapters', type=Path, required=True)
    test.add_argument('--split', choices=('calibration', 'test'), required=True)
    test.add_argument('--images', nargs='*', default=())
    test.add_argument('--crop-size', type=int, default=0)
    metrics.add_argument('--decoded', type=Path, required=True)
    metrics.add_argument('--output', type=Path, required=True)
    metrics.add_argument('--byte-tolerance', type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'输出已存在: {args.output}')
    if args.action == 'score':
        if args.byte_tolerance < 0:
            parser.error('字节容差必须非负')
        score(args)
    else:
        splits = read_splits(args.manifest)
        if args.action == 'train':
            if (args.updates <= 0 or not 128 <= args.crop_size <= 512 or args.crop_size % 64
                    or not 0 < args.lr < 1 or not 0 < args.rate_weight < 100 or not 0 <= args.dists_weight < 100):
                parser.error('训练参数无效')
            train(args, splits)
        else:
            if args.crop_size < 0:
                parser.error('裁剪尺寸必须非负')
            evaluate(args, splits)


if __name__ == '__main__':
    main()
