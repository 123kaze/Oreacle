#!/usr/bin/env python3
"""在 DIV2K 校准图验收 OneDC 空间量化和实际字节匹配。"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

from PIL import Image
import torch


def from_sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = from_sibling('baseline17', '17_onedc_baseline.py')
spatial = from_sibling('spatial18', '18_onedc_spatial_prior.py')


def match_bytes(encode, target):
    cache = {}

    def measure(scale):
        if scale not in cache:
            cache[scale] = encode(scale)
        return len(cache[scale][0])

    lo, hi = -160, 160
    while lo <= hi:
        scale = (lo + hi) // 2
        size = measure(scale)
        if size == target:
            return scale, cache[scale], len(cache)
        if size > target:
            lo = scale + 1
        else:
            hi = scale - 1

    def key(scale):
        return abs(len(cache[scale][0]) - target), abs(scale), scale

    best = min(cache, key=key)
    for scale in range(max(-256, best - 4), min(256, best + 4) + 1):
        if measure(scale) == target:
            return scale, cache[scale], len(cache)
    scale = min(cache, key=key)
    return scale, cache[scale], len(cache)


def verify_trace(encoded, decoded):
    for key in ('y_hat', 'delta', 'proxy'):
        if not torch.equal(encoded[key], decoded[key]):
            raise RuntimeError(f'OQ01 解码 {key} 不一致')
    for key in ('symbols', 'indexes'):
        if not all(torch.equal(a, b) for a, b in zip(encoded[key], decoded[key], strict=True)):
            raise RuntimeError(f'OQ01 解码 {key} 不一致')


def replay(model, stream, lut):
    config, body = spatial.Step.unpack(stream)
    quantizer = spatial.SpatialPrior(model.codec_model, config, lut)
    with quantizer.attach():
        rgb = model.decode(stream=body)
    return rgb, quantizer.trace, config


@torch.no_grad()
def process(model, device, reference, out_dir, args, lut):
    from modules.entropy.utils import get_padding_size

    codec = model.codec_model
    pixels = base.read_rgb(reference)
    h, w = pixels.shape[:2]
    if args.crop_size:
        side = args.crop_size
        if side > min(h, w):
            raise ValueError(f'裁剪大于原图: {reference}')
        pixels = pixels[(h-side)//2:(h-side)//2+side, (w-side)//2:(w-side)//2+side].copy()
        h, w = pixels.shape[:2]
    tensor = torch.from_numpy(pixels).to(device).permute(2, 0, 1)[None].contiguous().float() / 127.5 - 1
    padding = get_padding_size(h, w, p=codec.ds)
    tensor = torch.nn.functional.pad(tensor, padding, mode='replicate')
    torch.manual_seed(args.seed)
    source_latent = model.vae_encode_image(tensor)
    analysis = []

    def cache_analysis(_module, _input, output):
        analysis.append(output)

    hook = codec.enc.register_forward_hook(cache_analysis)
    try:
        with model.network_context_manager:
            native, _ = codec.encode(tensor, source_latent, w, h)
    finally:
        hook.remove()
    (recorded,) = analysis
    out_dir.mkdir(exist_ok=False)
    (out_dir / 'native.bin').write_bytes(native)
    rows = {}

    def encode(arm, scale):
        beta = 0 if arm == 'uniform' else args.beta_q8
        config = spatial.Step(arm, scale, beta)
        quantizer = spatial.SpatialPrior(codec, config, lut)
        with patch.object(codec.enc, 'forward', return_value=recorded), quantizer.attach(), model.network_context_manager:
            stream, report = codec.encode(tensor, source_latent, w, h)
        return config.pack(stream), quantizer.trace, report

    for arm in spatial.ARMS:
        if arm == 'uniform':
            scale = 0
            bundle = encode(arm, scale)
            if bundle[0][spatial.HEADER.size:] != native:
                raise RuntimeError(f'{reference.name}: Δ=1 未恢复发布版码流字节')
            target = len(bundle[0])
            trials = 1
        else:
            scale, bundle, trials = match_bytes(lambda k: encode(arm, k), target)
        stream, trace, native_rate = bundle
        path = out_dir / f'{arm}.oq01'
        path.write_bytes(stream)
        rgb, decoded, _ = replay(model, path.read_bytes(), lut)
        verify_trace(trace, decoded)
        if rgb.shape != (1, 3, h, w) or not torch.isfinite(rgb).all():
            raise RuntimeError(f'{path}: RGB 重建无效')
        rgb = ((rgb[0].clamp(-1, 1).float() + 1) * 127.5 + .5).byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(rgb).save(out_dir / f'{arm}.png')
        nbytes = path.stat().st_size
        rows[arm] = {'actual_bytes': nbytes, 'actual_bpp': 8*nbytes/(h*w), 'byte_error': nbytes-target,
                     'scale_q8': scale, 'search_trials': trials, 'sha256': hashlib.sha256(stream).hexdigest(),
                     'native_stream_bits': native_rate['bits_total'], 'roundtrip_exact': True,
                     'delta_min': float(trace['delta'].min()), 'delta_max': float(trace['delta'].max())}
    return {'image': reference.name, 'shape': [h, w], 'native_bytes': len(native), 'unit_native_exact': True,
            'extra_header_bytes': spatial.HEADER.size, 'arms': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=base.ROOT / 'third_party/OneDC')
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--beta-q8', type=int, default=160)
    parser.add_argument('--crop-size', type=int, default=512)
    parser.add_argument('--calibration-images', nargs='+', default=('0801.png', '0802.png'))
    for key in ('unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.beta_q8 <= 256 or not 0 <= args.crop_size <= 2048:
        parser.error('量化强度或裁剪尺寸无效')
    if args.output.exists():
        parser.error(f'输出已存在: {args.output}')
    split = json.loads(args.manifest.read_text())
    if split['protocol'] != 'DIV2K-HR-800-100/Kodak-24':
        parser.error('只接受 16 的 DIV2K/Kodak 隔离清单')
    named = {row['name']: Path(row['path']) for row in split['splits']['calibration']}
    if not len(set(args.calibration_images)) == len(args.calibration_images) or not set(args.calibration_images) <= named.keys():
        parser.error('必须指定校准清单内的不同 DIV2K 图，不能使用 Kodak')
    with torch.no_grad():
        model, device = base.load_model(args)
        lut = spatial.entropy_lut(model.codec_model.gaussian_encoder)
        args.output.mkdir(parents=True, exist_ok=False)
        rows = []
        for name in args.calibration_images:
            path = named[name]
            result = process(model, device, path, args.output / path.stem, args, lut)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
            rows.append(result)
        base.save_json(args.output / 'summary.json', {'checkpoint': args.checkpoint_dir.name,
                       'purpose': 'calibration_only', 'beta_q8': args.beta_q8,
                       'trained': False, 'rows': rows})


if __name__ == '__main__':
    main()
