#!/usr/bin/env python3
"""Audit a complete Stage 38 run and export per-dataset RD figures and tables locally."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean
import struct

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('protocol38', ROOT / 'src/38_onedc_protocol.py')
protocol = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(protocol)
DATASETS = {'Kodak': 24, 'DIV2K': 30, 'CLIC': 41}
RATES = ('1.8', '2.9', '4.6')
NAMES = {'Native': 'Native', 'Antithetic': 'Antithetic', 'M2': 'M2', 'R16': 'Bank R · 16',
         'S16': 'Bank S · 16', 'Fixed4': 'Fixed Top-4', 'Learned4': 'Learned Top-4'}
FIELDS = ('bpp', 'lpips', 'dists', 'ms_ssim', 'psnr_db', 'rd_stream_total', 'encode_sec',
          'decode_sec', 'search_trials', 'signaling_bpp', 'peak_allocated_mib', 'byte_error')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_record(folder, source, rate, methods, identity):
    item = read(folder / 'record.json')
    require(item['source'] == source and item['lock'] == identity and item['rate'] == float(rate)
            and list(item['methods']) == methods, f'Record does not match the lock in {folder}')
    w, h = source['crop_xywh'][2:]
    pixels = w * h
    target = item['methods']['Native']['actual_bytes']
    for name, row in item['methods'].items():
        key = f'{folder}/{name}'
        stream = folder / ('native.bin' if name == 'Native' else name + '.bin')
        data = stream.read_bytes()
        size = len(data)
        extra = 0 if name == 'Native' else 2 if name in ('Antithetic', 'M2') else 3
        require(hashlib.sha256(data).hexdigest() == row['stream_sha256'] and row['roundtrip_exact'], key)
        require(row['overhead'] == row['allocation_header_bytes'] == extra, key)
        if extra == 2:
            require(struct.unpack_from('>h', data)[0] == row['scale_q8'], key)
        if extra == 3:
            require(struct.unpack_from('<hB', data) == (row['scale_q8'], row['cand_idx']) and
                    row['independent_verified'], key)
            candidates = row['candidates']
            slots = [c['cand_idx'] for c in candidates]
            require(slots == row['slots'] and all(c['roundtrip_exact'] for c in candidates), key)
            if name != 'Learned4':
                require(slots == ([0, 6, 15, 8] if name == 'Fixed4' else list(range(16))), key)
            require(min((c['rd_stream_total'], c['cand_idx']) for c in candidates) ==
                    (row['rd_stream_total'], row['cand_idx']), f'Wrong winning slot in {key}')
        sh, sw, y_bytes, caption_bytes = struct.unpack_from('>4I', data, extra)
        require((sh, sw, y_bytes) == (h, w, row['y_bytes']) and
                size == extra + 16 + caption_bytes + y_bytes + row['z_bytes'], key)
        require(row['valid_pixels'] == pixels and row['width'] == w and row['height'] == h and
                row['actual_bytes'] == size and row['byte_error'] == size - target and
                row['bpp'] == 8 * size / pixels and row['signaling_bpp'] == 8 * extra / pixels, key)
        objective = row['lpips'] + row['dists'] + float(rate) * row['bpp']
        require(abs(row['rd_stream_total'] - objective) < 1e-9 and
                all(math.isfinite(row[k]) for k in FIELDS) and min(row['encode_sec'], row['decode_sec']) > 0,
                f'Invalid measurements in {key}')
        if source['save_png']:
            path = folder / (name + '.png')
            require(hashlib.sha256(path.read_bytes()).hexdigest() == row['png_sha256'], key)
            with Image.open(path) as im:
                require(im.size == (w, h) and im.format == 'PNG', key)
                im.verify()
    return item['methods']


def audit(root):
    lock = read(root / 'locked.json')
    identity = hashlib.sha256(json.dumps(lock, sort_keys=True, allow_nan=False).encode()).hexdigest()
    gates = read(root / 'gates/passed.json')
    require(gates['identity'] == identity and gates['historical_images'] == 24 and
            set(gates['checks']) == {'wide', 'tall', 'odd', 'largest'} and
            all(g['native_check']['unit_body_symbols_indexes_y_hat_rgb8_exact'] for g in gates['checks'].values()),
            'Incomplete or incompatible gate checks')
    methods = lock['methods']
    require(tuple(lock['rates']) == RATES and methods == list(NAMES)[:6 + int(bool(lock['predictor']))]
            and lock['fixed'] == [0, 6, 15, 8], 'Unexpected rates or methods')
    sources = lock['images']
    expected = {root / rate / r['dataset'] / Path(r['name']).stem / 'record.json'
                for rate in RATES for r in sources}
    present = set(root.glob('*/*/*/record.json'))
    require(len(sources) == 95 and len(expected) == 285 and expected == present,
            f'Expected exactly 285 locked records, found {len(expected & present)} matching. No plots generated.')
    summary = read(root / 'summary.json')
    require(summary['lock'] == identity and summary['complete'] and not summary['missing'] and
            summary['geometry'] == lock['geometry'] and tuple(summary['rates']) == RATES,
            'Missing or incompatible final summary')
    points, comparisons = [], []
    for ds, n in DATASETS.items():
        group = [r for r in sources if r['dataset'] == ds]
        require(len(group) == n and all(r['crop_xywh'] == protocol.crop_rectangle(r, lock['geometry'])
                                       for r in group), f'Unexpected geometry or source count in {ds}')
        result = summary['datasets'][ds]
        curves = result['rate_points']
        for rate in RATES:
            records = [verify_record(root / rate / ds / Path(r['name']).stem, r, rate, methods, identity)
                       for r in group]
            require(curves[rate]['n'] == n, f'Missing images in {ds} at {rate}')
            for name in methods:
                saved = curves[rate]['methods'][name]
                means = {k: mean(rec[name][k] for rec in records) for k in FIELDS}
                require(all(math.isclose(saved[k], v, rel_tol=1e-10, abs_tol=1e-12) for k, v in means.items()),
                        f'Rate-point mismatch in {ds} at {rate} for {name}')
                delta = saved['rd_vs_native']
                points.append(dict(dataset=ds, geometry=lock['geometry'], n=n, rate=rate, method=name,
                                   **means, delta_rd=delta['delta'], ci_low=delta['ci95'][0], ci_high=delta['ci95'][1],
                                   over_8_bytes=sum(abs(rec[name]['byte_error']) > 8 for rec in records)))
        for metric in ('lpips', 'dists'):
            def pairs(name):
                return [(curves[r]['methods'][name]['bpp'], curves[r]['methods'][name][metric]) for r in RATES]
            for name in methods[1:]:
                bd = protocol.bd_rate(pairs('Native'), pairs(name))
                saved = result['bd_vs_native'][name][metric]
                same = all(saved[k] == bd[k] for k in ('valid', 'reason', 'common_support'))
                # Linux and macOS libm can differ in the last few bits of expm1.
                if bd['valid']:
                    same = same and all(math.isclose(bd[k], saved[k], abs_tol=1e-9, rel_tol=1e-10)
                                        for k in ('pchip_pct', 'log_linear_pct', 'abs_gap_pp'))
                else:
                    same = same and saved == bd
                require(same, f'BD mismatch for {ds} {name} {metric}')
                require(set(result['per_image_bd']) == {ds + '/' + r['name'] for r in group},
                        f'Incomplete per-image BD evidence in {ds}')
                valid = sum(v[name][metric]['valid'] for v in result['per_image_bd'].values())
                lo, hi = bd['common_support'] or (None, None)
                comparisons.append(dict(dataset=ds, geometry=lock['geometry'], method=name, metric=metric,
                                        n=n, valid_image_curves=valid, common_low=lo, common_high=hi,
                                        **{k: v for k, v in bd.items() if k != 'common_support'}))
    return lock, points, comparisons


def export_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(output, lock, points, comparisons, metric):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    names = lock['methods'][1:]
    pairs = {(r['dataset'], r['method']): r for r in comparisons if r['metric'] == metric}
    ink, muted, grid, paper, accent = '#191919', '#595959', '#e5e5e5', '#ffffff', '#257de0'
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 9, 'axes.labelcolor': ink,
                         'text.color': ink, 'xtick.color': muted, 'ytick.color': muted,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': grid})
    fig, axes = plt.subplots(len(names), 3, figsize=(11, 2 * len(names) + 1.6), sharex='col', sharey='col',
                             facecolor=paper)
    fig.subplots_adjust(left=.096, right=.979, bottom=.09, top=.878, wspace=.28, hspace=.47)
    fig.text(.045, .968, f'{metric.upper()} versus bits per pixel', size=17, weight='bold', va='top')
    geometry = ('Full-resolution images' if lock['geometry'] == 'native' else
                'Kodak originals and 384 × 384 center crops of DIV2K and CLIC')
    fig.text(.045, .938, f'{geometry}  ·  Three checkpoints per curve  ·  Lower {metric.upper()} is better',
             color=muted, size=10, va='top')
    for j, (ds, n) in enumerate(DATASETS.items()):
        for i, name in enumerate(names):
            ax = axes[i, j]
            for method, color, marker, linestyle in [('Native', muted, 'o', '--'), (name, accent, '^', '-')]:
                xy = sorted((q['bpp'], q[metric]) for q in points if q['dataset'] == ds and q['method'] == method)
                x, y = zip(*xy)
                ax.plot(x, y, color=color, linewidth=1.5, marker=marker, markersize=7, label=method,
                        linestyle=linestyle, solid_capstyle='round', solid_joinstyle='round',
                        markeredgecolor=paper, markeredgewidth=1.3)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color=grid, linewidth=.7)
            ax.tick_params(length=0, pad=4)
            ax.margins(x=.12, y=.15)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            bd = pairs[ds, name]
            value = (f"{bd['pchip_pct']:+.2f}% / {bd['log_linear_pct']:+.2f}%" if bd['valid'] else 'Invalid curve')
            ax.set_title(value, loc='right', fontsize=8.4, color=muted, pad=6)
            ax.set_title(NAMES[name], loc='left', fontsize=9, weight='bold', pad=6)
            if not i:
                ax.text(.5, 1.28, f'{ds}  (n = {n})', fontsize=11, weight='bold',
                        ha='center', va='bottom', transform=ax.transAxes)
            if i == len(names) - 1:
                ax.set_xlabel('Bits per pixel', labelpad=6)
            if not j:
                ax.set_ylabel(metric.upper(), labelpad=8)
    handles, _ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, ['Native', 'Named method'], loc='upper right', bbox_to_anchor=(.98, .979),
               ncols=2, frameon=False, handlelength=2.8, fontsize=10)
    fig.text(.045, .029, 'BD-rate vs Native (%)    PCHIP / log-linear    ·    Shared quality range only    ·    Negative values indicate bitrate savings.',
             color=muted, size=9)
    for suffix in ('pdf', 'png'):
        fig.savefig(output / f'{metric}_rd.{suffix}', dpi=300, facecolor=paper)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs/figures/stage38')
    args = parser.parse_args()
    lock, points, comparisons = audit(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    export_csv(args.out / 'rate_points.csv', points)
    export_csv(args.out / 'bd_vs_native.csv', comparisons)
    for metric in ('lpips', 'dists'):
        plot(args.out, lock, points, comparisons, metric)
    print(f'Validated 285 image-rate records and wrote the figures and tables to {args.out}')


if __name__ == '__main__':
    main()
