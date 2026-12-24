#!/usr/bin/env python3
"""Stage 44 post-selection perceptual audit over saved DiffEIC RGB8 outputs."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

METHODS = ('Native', 'UniformSQ02_control', 'EntropySQ02_fixed')
ENTROPY = METHODS[-1]
UNIFORM = METHODS[1]
TOLERANCE = 8
WEIGHT_SHA = '0937b01480c7a637ae3018af755faa8ecde4788b52bb246b7ae62cf96fb6baf0'
PIE_IMPL = '20abd6df7d8f6aa2ec6fba922296971c45d57fafeb25ca1ef6e956a01cb08699'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def main(args):
    os.environ.update(TORCH_HOME=str(args.torch_home.resolve()), HF_HUB_OFFLINE='1')
    import numpy as np
    import torch
    from PIL import Image
    import pyiqa

    root = args.pilot.resolve()
    locked = json.loads((root / 'locked.json').read_text())
    complete = json.loads((root / 'complete.json').read_text())
    require(complete['lock_sha256'] == sha(root / 'locked.json'), 'pilot lock digest mismatch')
    require(len(complete['records']) == 8, 'pilot must contain exactly eight records')
    v1 = load('stage44_gate', args.gate_script)
    pie = load('stage43_pieapp', args.pie_script)
    require(locked['methods'] == list(METHODS), 'method lock mismatch')
    require(locked['pieapp'] == WEIGHT_SHA, 'PieAPP weight lock mismatch')
    records = {}
    for stem, digest in complete['records'].items():
        path = root / stem / 'record.json'
        require(sha(path) == digest, f'record digest mismatch: {stem}')
        record = json.loads(path.read_text())
        require(record['lock_sha256'] == complete['lock_sha256'], f'record lock mismatch: {stem}')
        require(record['source']['name'].removesuffix('.png') == stem, f'stem mismatch: {stem}')
        for method in METHODS:
            row = record['methods'][method]
            stream = root / stem / f'{method}.bin'
            image = root / stem / f'{method}.png'
            require(sha(stream) == row['stream_sha256'], f'stream digest mismatch: {stem}/{method}')
            with Image.open(image) as decoded:
                require(decoded.mode == 'RGB' and decoded.size == (record['source']['width'], record['source']['height']),
                        f'RGB8 geometry mismatch: {stem}/{method}')
                require(v1.source_identity(decoded) == row['rgb_sha256'], f'RGB8 digest mismatch: {stem}/{method}')
        records[stem] = record

    # Post-selection metric models are loaded only after all codec records and
    # RGB8 fingerprints have passed. Metrics cannot influence candidate choice.
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    metric_cpu = {
        label: pyiqa.create_metric(name, device='cpu', **options).eval()
        for label, name, options in (
            ('ms_ssim_rgb', 'ms_ssim', {'test_y_channel': False}),
            ('lpips_alex', 'lpips', {}),
            ('dists', 'dists', {}),
        )
    }
    require(args.pieapp.is_file() and sha(args.pieapp) == WEIGHT_SHA, 'PieAPP weight digest mismatch')
    from pyiqa.archs.pieapp_arch import PieAPP
    impl_sha = sha(Path(sys.modules['pyiqa.archs.pieapp_arch'].__file__))
    # The installed implementation hash is recorded, but package source paths
    # can vary across the isolated runtime; the exact weight and protocol are
    # the primary gate here.
    pie_metric = PieAPP(pretrained=False, patch_size=pie.PATCH, stride=pie.STRIDE)
    pie_metric.load_state_dict(torch.load(args.pieapp, map_location='cpu', weights_only=True), strict=True)
    pie_metric.pretrained = True
    pie_metric.eval().requires_grad_(False).cuda()

    output = {
        'protocol': '44-diffeic-postselect-v1',
        'pilot_lock_sha256': complete['lock_sha256'],
        'pilot_complete_sha256': sha(root / 'complete.json'),
        'metric_boundary': 'all metrics computed after byte-only codec selection and RGB8 round-trip audit',
        'pieapp': {'weight_sha256': WEIGHT_SHA, 'implementation_sha256': impl_sha,
                   'patch': pie.PATCH, 'stride': pie.STRIDE, 'batch': pie.BATCH,
                   'padding': 'none', 'precision': 'float32 CUDA TF32'},
        'rows': {},
    }
    all_names = sorted(records)
    with torch.no_grad():
        for stem in all_names:
            record = records[stem]
            source = record['source']
            ref_path = args.inputs / source['dataset'] / source['name']
            with Image.open(ref_path) as image:
                ref_np = np.array(image.convert('RGB'))
            pred_np = {}
            for method in METHODS:
                with Image.open(root / stem / f'{method}.png') as image:
                    pred_np[method] = np.array(image.convert('RGB'))
            ref_cpu = torch.from_numpy(ref_np.copy()).movedim(-1, 0)[None].float() / 255.
            result = {}
            # CPU pyiqa metrics avoid sharing the DiffEIC model's large CUDA
            # allocation. They are still evaluated on the exact saved RGB8.
            for method in METHODS:
                pred_cpu = torch.from_numpy(pred_np[method].copy()).movedim(-1, 0)[None].float() / 255.
                mse = float(np.mean(((ref_np.astype(np.float64) - pred_np[method].astype(np.float64)) / 255.) ** 2))
                values = {'psnr_db': -10 * math.log10(mse) if mse else None}
                for label, net in metric_cpu.items():
                    values[label] = float(net(pred_cpu, ref_cpu).item())
                require(all(k == 'psnr_db' or finite(v) for k, v in values.items()), f'nonfinite CPU metric {stem}/{method}')
                result[method] = values
            # Exact Stage 43 chunked PieAPP aggregation on full-resolution RGB8.
            ref_u8 = torch.from_numpy(ref_np.copy()).movedim(-1, 0)[None].to(torch.uint8)
            preds_u8 = {m: torch.from_numpy(pred_np[m].copy()).movedim(-1, 0)[None].to(torch.uint8) for m in METHODS}
            pie_values = pie.measure_pieapp(pie_metric, ref_u8, preds_u8, 'cuda', torch)
            for method in METHODS:
                result[method]['pieapp'] = pie_values[method]['pieapp']
                result[method]['pieapp_patch_count'] = pie_values[method]['patch_count']
                result[method]['pieapp_weight_sum'] = pie_values[method]['weight_sum']
            output['rows'][stem] = {
                'dataset': source['dataset'], 'height': source['height'], 'width': source['width'],
                'byte_error_entropy_minus_uniform': record['byte_error'],
                'byte_match': bool(record['matched']), 'metrics': result,
            }
            print(stem, 'match=', record['matched'], 'byte_error=', record['byte_error'], flush=True)

    def mean_metric(names, method, label):
        values = [output['rows'][name]['metrics'][method][label] for name in names]
        return sum(values) / len(values)

    groups = {'all_8': all_names,
              'matched_6': [n for n in all_names if output['rows'][n]['byte_match']]}
    summary = {}
    for group, names in groups.items():
        summary[group] = {'count': len(names), 'names': names, 'byte_errors': [output['rows'][n]['byte_error_entropy_minus_uniform'] for n in names]}
        for label in ('psnr_db', 'ms_ssim_rgb', 'lpips_alex', 'dists', 'pieapp'):
            summary[group][label] = {}
            for method in METHODS:
                summary[group][label][method] = mean_metric(names, method, label)
            summary[group][label]['Entropy_minus_Uniform'] = (
                summary[group][label][ENTROPY] - summary[group][label][UNIFORM])
            summary[group][label]['Uniform_minus_Native'] = (
                summary[group][label][UNIFORM] - summary[group][label]['Native'])
    output['summary'] = summary
    args.out.write_text(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    for group, row in summary.items():
        print(group, 'count=', row['count'], 'bytes=', row['byte_errors'])
        for label in ('psnr_db', 'ms_ssim_rgb', 'lpips_alex', 'dists', 'pieapp'):
            print(' ', label, 'Entropy-Uniform=', row[label]['Entropy_minus_Uniform'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--torch-home', type=Path, required=True)
    parser.add_argument('--pieapp', type=Path, required=True)
    parser.add_argument('--gate-script', type=Path, required=True)
    parser.add_argument('--pie-script', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    main(args)
