#!/usr/bin/env python3
"""DiffEIC 真实码流的空间量化、字节匹配与训练缓存。"""

import argparse
import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
TRAIN = tuple(f'kodim{i:02}' for i in range(1, 13))
CALIBRATION = tuple(f'kodim{i:02}' for i in range(13, 17))
TEST = tuple(f'kodim{i:02}' for i in range(17, 25))
ARMS = ('uniform', 'entropy', 'shuffled')
PROXIES = ('first_slice', 'zero_symbol_rollout')
BETA_Q8 = 160
MATCH_TOLERANCE = 8
HEADER = struct.Struct('>4sBBhhHH')
MAGIC = b'SQ02'


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sq = load_script('diffeic_sq01', Path(__file__).with_name('12_diffeic_spatial_quantization.py'))


def common_arguments(parser):
    parser.add_argument('--repo', type=Path, default=ROOT / 'third_party/DiffEIC')
    parser.add_argument('--gate-script', type=Path, default=Path(__file__).with_name('09_diffeic_entropy_gate.py'))
    for key in ('state', 'images', 'output'):
        parser.add_argument(f'--{key}', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=231)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def native_path(root, name):
    if name == 'kodim01':
        return root / 'kodim01-baseline' / 'kodim01.bin'
    return root / 'kodak23-entropy-gate' / name / f'{name}.bin'


def load_pixels(root, name):
    with Image.open(root / f'{name}.png') as image:
        return np.array(image.convert('RGB'))


def pixels_tensor(pixels, device):
    from utils.image import pad

    return torch.from_numpy(pad(pixels, scale=64)).to(device).permute(2, 0, 1)[None].contiguous().float() / 255


def rollout_proxy(codec, z_hat, cdf_lut):
    """按发布版顺序以零残差填充所有切片，只依赖已解出的 z。"""
    hyper = codec.hyper_dec(z_hat)
    recovered, entropies = [], []
    for i in range(len(codec.slice_ch)):
        shared = [codec.channel_context[i](torch.cat(recovered, 1)), hyper] if i else [hyper]
        scales_a, means_a = codec.entropy_parameters_anchor[i](torch.cat(shared, 1)).chunk(2, 1)
        anchor = sq.unsqueeze(sq.squeeze(means_a, True), True)
        local = codec.local_context[i](anchor)
        scales_b, means_b = codec.entropy_parameters_nonanchor[i](torch.cat([local, *shared], 1)).chunk(2, 1)
        recovered.append(anchor + sq.unsqueeze(sq.squeeze(means_b, False), False))
        for is_anchor, scales in ((True, scales_a), (False, scales_b)):
            indexes = codec.gaussian_conditional.build_indexes(sq.squeeze(scales, is_anchor)).cpu().long()
            entropies.append(sq.unsqueeze(cdf_lut[indexes].sum(1, keepdim=True), is_anchor))
    return torch.stack(entropies).sum(0).double()


def proxy_from_z(codec, z_strings, shape, proxy_name, cdf_lut):
    deterministic = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    try:
        z_hat = codec.entropy_bottleneck.decompress(z_strings, shape)
        if proxy_name == 'zero_symbol_rollout':
            return rollout_proxy(codec, z_hat, cdf_lut)
        first = codec.entropy_parameters_anchor[0](codec.hyper_dec(z_hat))
        return sq.hyper_entropy_proxy(codec, first.chunk(2, 1)[0])
    finally:
        torch.backends.cudnn.deterministic = deterministic


def run_codec(codec, z_strings, shape, config, proxy, *, y=None, payload=None):
    # 复用 12 的同一条 rANS 因果实现。代理已从 z 独立计算。
    with patch.object(sq, 'hyper_entropy_proxy', return_value=proxy):
        return sq.process_y(codec, z_strings, shape, config, y=y, payload=payload)


def framed_payload(shape, encoded, z_strings, config, proxy_name, size):
    return (HEADER.pack(MAGIC, ARMS.index(config.mode), PROXIES.index(proxy_name),
                        config.scale_q8, config.beta_q8, *size)
            + sq.serialize_native(shape, encoded['payload'], z_strings))


def decode_file(codec, path, cdf_lut):
    from utils.utils import read_body

    with path.open('rb') as stream:
        magic, arm, proxy_id, scale, beta, w, h = HEADER.unpack(stream.read(HEADER.size))
        if magic != MAGIC or arm >= len(ARMS) or proxy_id >= len(PROXIES) or not w or not h:
            raise ValueError(f'SQ02 头部无效: {path}')
        config = sq.Quantization(ARMS[arm], scale, beta)
        config.validate()
        streams, shape = read_body(stream)
        if len(streams) != 2 or stream.read(1):
            raise ValueError(f'SQ02 码流布局无效: {path}')
    proxy = proxy_from_z(codec, streams[1], shape, PROXIES[proxy_id], cdf_lut)
    decoded = run_codec(codec, streams[1], shape, config, proxy, payload=streams[0][0])
    return decoded, config, (w, h)


def match_bytes(encode, target):
    """用实编码搜索 Q8 步长，邻近候选以实测字节择优。"""
    candidates = {}

    def measure(scale):
        if scale not in candidates:
            candidates[scale] = encode(scale)
        return candidates[scale][0]

    lower, upper = -128, 128
    scale = 0
    while lower <= upper:
        error = measure(scale) - target
        if error == 0:
            return scale, candidates[scale], len(candidates)
        if error > 0:
            lower = scale + 1
        else:
            upper = scale - 1
        scale = (lower + upper) // 2
    closest = min(candidates, key=lambda key: (abs(candidates[key][0] - target), abs(key), key))
    for scale in range(max(-256, closest - 4), min(256, closest + 4) + 1):
        if measure(scale) == target:
            return scale, candidates[scale], len(candidates)
    best = min(candidates, key=lambda key: (abs(candidates[key][0] - target), abs(key), key))
    return best, candidates[best], len(candidates)


def rank_agreement(proxy, truth):
    x, y = proxy.flatten().cpu().numpy(), truth.flatten().cpu().numpy()
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {'spearman': None, 'top_quartile_overlap': None}
    count = len(x) // 4
    top_x = np.argsort(x, kind='stable')[-count:]
    top_y = np.argsort(y, kind='stable')[-count:]
    return {'spearman': float(spearmanr(x, y).statistic),
            'top_quartile_overlap': float(np.intersect1d(top_x, top_y).size / count)}


def spatial_cost(cost, ranking):
    cost = cost.flatten().cpu()
    order = ranking.flatten().cpu().argsort(stable=True)
    count = order.numel() // 4
    return {'low': float(cost[order[:count]].mean()), 'high': float(cost[order[-count:]].mean())}


def coarse_edge_map(pixels):
    """低分辨率亮度边缘的诊断代理，以 /16 网格比较结构附近的符号成本。"""
    rgb = torch.from_numpy(pixels).float()
    lum = (rgb * rgb.new_tensor([0.2126, 0.7152, 0.0722])).sum(-1)[None, None]
    low = F.avg_pool2d(lum, 8)
    dx = F.pad(low.diff(dim=-1).abs(), (0, 1, 0, 0))
    dy = F.pad(low.diff(dim=-2).abs(), (0, 0, 0, 1))
    return F.avg_pool2d(dx + dy, 2)


def analysis(model, pixels, native=None):
    from utils.utils import read_body

    codec = model.preprocess_model
    control = pixels_tensor(pixels, model.device)
    ref = model.encode_first_stage(control * 2 - 1).mode() * model.scale_factor
    y = codec.encoder(control, ref)
    if native is None:
        z = codec.hyper_enc(y, ref)
        return ref, y, codec.entropy_bottleneck.compress(z), tuple(z.shape[-2:])
    with native.open('rb') as stream:
        streams, shape = read_body(stream)
    return ref, y, streams[1], tuple(shape)


def quantized_inputs(model, pixels, native, output, proxy_name, lut, full_h):
    codec = model.preprocess_model
    h, w = pixels.shape[:2]
    ref, y, z_strings, shape = analysis(model, pixels, native)
    proxy = proxy_from_z(codec, z_strings, shape, proxy_name, lut)
    edges = coarse_edge_map(pixels) if full_h is not None else None
    if edges is not None and edges.shape != full_h.shape:
        raise ValueError('边缘图与熵图未对齐，评估图像尺寸须为 64 的倍数')
    inputs, stats = {}, {}
    target = None
    for arm in ARMS:
        beta = 0 if arm == 'uniform' else BETA_Q8

        def encode(scale):
            config = sq.Quantization(arm, scale, beta)
            encoded = run_codec(codec, z_strings, shape, config, proxy, y=y)
            payload = framed_payload(shape, encoded, z_strings, config, proxy_name, (w, h))
            return len(payload), payload, encoded, config

        if target is None:
            target, payload, encoded, config = encode(0)
            trials = 1
        else:
            _, (_, payload, encoded, config), trials = match_bytes(encode, target)
        path = output / f'{arm}.sq02'
        with path.open('xb') as stream:
            stream.write(payload)
        replay, decoded_config, size = decode_file(codec, path, lut)
        if size != (w, h) or config != decoded_config:
            raise RuntimeError(f'文件头往返失败: {path}')
        for key in ('y_hat', 'z_hat', 'delta', 'proxy'):
            if not torch.equal(replay[key], encoded[key]):
                raise RuntimeError(f'{path}: {key} 往返不一致')
        for key in ('symbol_sha256', 'cdf_index_sha256'):
            if replay[key] != encoded[key]:
                raise RuntimeError(f'{path}: {key} 往返不一致')
        delta = replay['delta'].log2()
        hint = codec.decoder(replay['y_hat'], codec.f_c(replay['z_hat']))
        inputs[arm] = {'hint': hint.cpu(), 'log2_step': delta.cpu()}
        physical_bytes = path.stat().st_size
        cost = encoded['modeled_bits']
        stats[arm] = {'bytes': physical_bytes, 'byte_error': physical_bytes - target,
                      'bpp': 8 * physical_bytes / (h * w), 'sha256': hashlib.sha256(payload).hexdigest(),
                      'scale_q8': config.scale_q8, 'beta_q8': beta, 'search_trials': trials,
                      'y_bytes': len(encoded['payload']), 'z_bytes': len(z_strings[0]),
                      'escapes': encoded['escape_symbols'], 'roundtrip_exact': True,
                      'by_proxy_quartile': spatial_cost(cost, proxy)}
        if full_h is not None:
            stats[arm]['by_full_entropy_quartile'] = spatial_cost(cost, full_h)
            stats[arm]['by_coarse_edge_quartile'] = spatial_cost(cost, edges)
    return ref.cpu(), inputs, stats


@torch.no_grad()
def run(args):
    gate = sq.load_gate_methods(args.gate_script)
    model = gate.make_model(args)
    from utils.utils import read_body

    codec = model.preprocess_model
    gaussian = codec.gaussian_conditional
    lut = gate.cdf_entropy(gaussian.quantized_cdf.cpu(), gaussian.cdf_length.cpu())
    args.output.mkdir(parents=True, exist_ok=False)
    calibration = {}
    for name in CALIBRATION:
        native = native_path(args.native_root, name)
        _, full = gate.decode_with_entropy(model, native)
        with native.open('rb') as stream:
            streams, shape = read_body(stream)
        calibration[name] = {method: rank_agreement(proxy_from_z(codec, streams[1], shape, method, lut), full)
                             for method in PROXIES}
    means = {method: float(np.mean([row[method]['spearman'] for row in calibration.values()
                                   if row[method]['spearman'] is not None])) for method in PROXIES}
    proxy_name = max(PROXIES, key=means.get)
    save_json(args.output / 'calibration.json', {'selected': proxy_name, 'mean_spearman': means, 'images': calibration})
    print(f'校准选择 {proxy_name}: {means}', flush=True)

    results = {}
    for name in TEST:
        directory = args.output / 'test' / name
        directory.mkdir(parents=True)
        native = native_path(args.native_root, name)
        native_hint, full = gate.decode_with_entropy(model, native)
        pixels = load_pixels(args.images, name)
        ref, inputs, stats = quantized_inputs(model, pixels, native, directory, proxy_name, lut, full)
        native_bytes = native.read_bytes()
        native_replay = (directory / 'uniform.sq02').read_bytes()[HEADER.size:] == native_bytes
        with native.open('rb') as stream:
            streams, shape = read_body(stream)
        proxy_metrics = {method: rank_agreement(proxy_from_z(codec, streams[1], shape, method, lut), full)
                         for method in PROXIES}
        torch.save({'ref': ref, 'quant': inputs, 'native_hint': native_hint.cpu(), 'native_entropy': full.cpu()},
                   directory / 'conditions.pt')
        results[name] = {'native_bytes': len(native_bytes), 'native_sha256': hashlib.sha256(native_bytes).hexdigest(),
                         'uniform_native_body_replay_exact': native_replay,
                         'matched': all(abs(row['byte_error']) <= MATCH_TOLERANCE for row in stats.values()),
                         'proxy_agreement': proxy_metrics, 'arms': stats}
        print(f'{name} 实际字节 {[v["bytes"] for v in stats.values()]}', flush=True)
    save_json(args.output / 'rate.json', {'extra_header_bytes': HEADER.size, 'proxy': proxy_name,
                                        'byte_tolerance': MATCH_TOLERANCE, 'test': results})

    rng = np.random.default_rng(args.seed)
    training = []
    for name in TRAIN:
        pixels = load_pixels(args.images, name)
        for crop_id in range(args.crops):
            top = int(rng.integers(pixels.shape[0] - args.crop_size + 1))
            left = int(rng.integers(pixels.shape[1] - args.crop_size + 1))
            crop = pixels[top:top + args.crop_size, left:left + args.crop_size]
            directory = args.output / 'train' / f'{name}-{crop_id:02}'
            directory.mkdir(parents=True)
            native = directory / 'native.bin'
            model.apply_condition_compress(pixels_tensor(crop, model.device), native, *crop.shape[:2])
            native_hint, full = gate.decode_with_entropy(model, native)
            ref, inputs, stats = quantized_inputs(model, crop, native, directory, proxy_name, lut, None)
            torch.save({'ref': ref, 'quant': inputs, 'native_hint': native_hint.cpu(), 'native_entropy': full.cpu()},
                       directory / 'conditions.pt')
            training.append({'image': name, 'crop': [top, left, args.crop_size],
                             'directory': directory.name, 'bytes': {arm: row['bytes'] for arm, row in stats.items()}})
        print(f'{name} 训练块已准备，累计 {len(training)}', flush=True)
    save_json(args.output / 'training.json', {'seed': args.seed, 'train_images': TRAIN, 'test_images': TEST,
                                            'calibration_images': CALIBRATION, 'patches': training})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument('--native-root', type=Path, required=True)
    parser.add_argument('--crop-size', type=int, default=256)
    parser.add_argument('--crops', type=int, default=4)
    args = parser.parse_args()
    if args.crops < 1 or not 64 <= args.crop_size <= 512 or args.crop_size % 64:
        parser.error('裁剪尺寸须为 64 的倍数，且裁剪数须为正')
    run(args)


if __name__ == '__main__':
    main()
