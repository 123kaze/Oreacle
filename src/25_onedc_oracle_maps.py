#!/usr/bin/env python3
"""离线分析第 23/24 阶段保存的自由步长图；不把步长当成局部码率。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
GROUPS = ('flat', 'edge', 'texture')


def features(source):
    y = np.asarray(source, dtype=np.float64) @ np.array([.299, .587, .114]) / 255

    def pool(x):
        return x.reshape(32, 16, 32, 16).mean(axis=(1, 3))

    # 平滑后亮度梯度测量粗边缘；高通残差 RMS 测量细节能量，两者可重叠。
    gy, gx = np.gradient(gaussian_filter(y, sigma=2))
    coarse = pool(np.hypot(gx, gy))
    fine = np.sqrt(pool((y - gaussian_filter(y, sigma=1)) ** 2))
    edge = coarse >= np.quantile(coarse, .75)
    flat = (coarse <= np.quantile(coarse, .25)) & (fine <= np.quantile(fine, .25))
    texture = (fine >= np.quantile(fine, .75)) & (coarse < np.median(coarse))
    return coarse, fine, {'flat': flat, 'edge': edge, 'texture': texture}


def summarize(rows):
    # 图像而非 1024 个空间格是独立重采样单位；小样本只作探索性诊断。
    rng = np.random.default_rng(231)
    summary = {}
    for key in ('rho_coarse', 'rho_fine', 'neighbor_rho', 'lpips_delta', 'dists_delta',
                'flat_log2', 'edge_log2', 'texture_log2', 'edge_minus_flat', 'edge_minus_texture'):
        values = np.array([r[key] for r in rows if r[key] is not None])
        if values.size:
            boot = rng.choice(values, size=(10000, values.size), replace=True).mean(axis=1)
            summary[key] = {'n': len(values), 'mean': float(values.mean()), 'negative': int((values < 0).sum()),
                            'ci95': np.quantile(boot, [.025, .975]).tolist()}
    return summary


def rho(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x.ravel(), y.ravel()).statistic)


def analyze(folder, restart, result, coarse, fine, groups):
    q = result['restarts'][restart]
    u = np.load(folder / f'oracle_{restart}.npy', allow_pickle=False)[0, 0].astype(np.float64)
    if u.shape != (32, 32) or not np.isfinite(u).all():
        raise ValueError(f'{folder}: 量化图网格不符')
    relative = u - u.mean()
    a = np.r_[relative[1:].ravel(), relative[:, 1:].ravel()]
    b = np.r_[relative[:-1].ravel(), relative[:, :-1].ravel()]
    row = {'image': folder.name, 'restart': restart, 'scale_q8': q['scale_q8'],
           'rho_coarse': rho(relative, coarse), 'rho_fine': rho(relative, fine), 'neighbor_rho': rho(a, b),
           'lpips_delta': q['lpips'] - result['native']['lpips'], 'dists_delta': q['dists'] - result['native']['dists']}
    for name, mask in groups.items():
        row[name + '_count'] = int(mask.sum())
        row[name + '_log2'] = float(relative[mask].mean()) if mask.any() else None
    for name in ('flat', 'texture'):
        row['edge_minus_' + name] = row['edge_log2'] - row[name + '_log2'] if row[name + '_count'] else None
    return row, relative


def draw_maps(items, dest, title, dark):
    # 各图使用同一截断范围；灰色仅代表相对步长为 1。每格的数值另存 CSV。
    if dark:
        bg, ink, colors = '#191919', '#F2F2F2', ('#459BDB', '#393939', '#DD843D')
    else:
        bg, ink, colors = '#FFFFFF', '#202428', ('#2468A2', '#EEEEEE', '#B35318')
    lo, neutral, hi = np.array([ImageColor.getrgb(c) for c in colors], dtype=float)
    canvas = Image.new('RGB', (1060, 158 + 288 * ((len(items) + 1) // 2)), bg)
    draw = ImageDraw.Draw(canvas)
    font_path = Path('/System/Library/Fonts/Helvetica.ttc')

    def text(x, y, value, size):
        f = ImageFont.truetype(str(font_path), size) if font_path.is_file() else ImageFont.load_default(size=size)
        draw.text((x, y), value, font=f, fill=ink)

    text(24, 14, title, 26)
    text(24, 53, 'Source / relative log2 step   |   16 x 16 px per cell   |   not a spatial bit count', 18)
    for x, c, label in zip((24, 342, 628), colors, ('Finer: -0.25 or below', 'Neutral: 0', 'Coarser: +0.25 or above')):
        draw.rectangle((x, 90, x + 18, 108), fill=c)
        text(x + 28, 88, label, 18)
    for i, (source, data, row) in enumerate(items):
        x, y = 24 + i % 2 * 514, 130 + i // 2 * 288
        text(x, y, f"{row['image']}    start {row['restart']}    |    source", 17)
        text(x + 248, y, 'relative quantization step', 17)
        v = np.clip(data / .25, -1, 1)[..., None]
        rgb = neutral + np.maximum(-v, 0) * (lo - neutral) + np.maximum(v, 0) * (hi - neutral)
        canvas.paste(source.resize((240, 240), Image.Resampling.LANCZOS), (x, y + 28))
        canvas.paste(Image.fromarray(rgb.round().astype('uint8')).resize((240, 240), Image.Resampling.NEAREST), (x + 248, y + 28))
    canvas.save(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('oracle', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/results/25_onedc_oracle_maps')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summary = json.loads((args.oracle / 'summary.json').read_text())
    dataset = {'zero': [], 'selected': []}
    trajectories = []
    with (args.output / 'cells.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['series', 'image', 'restart', 'row', 'col', 'coarse', 'fine', 'region', 'relative_log2_step', 'precast_delta'])
        for name in summary['images']:
            folder = args.oracle / Path(name).stem
            result = json.loads((folder / 'result.json').read_text())
            source = Image.open(folder / 'source.png').convert('RGB')
            coarse, fine, groups = features(source)
            for series, restart in [('zero', 0), ('selected', result['best_restart'])]:
                row, data = analyze(folder, restart, result, coarse, fine, groups)
                dataset[series].append((source, data, row))
                for y, x in np.ndindex(data.shape):
                    region = next((k for k in GROUPS if groups[k][y, x]), 'other')
                    writer.writerow([series, folder.name, restart, y, x, coarse[y, x], fine[y, x], region,
                                     data[y, x], 2 ** (data[y, x] + row['scale_q8'] / 256)])
            hist = json.loads((folder / 'oracle_0.json').read_text())['history']
            losses = np.array([r['loss'] for r in hist])
            perceptual = np.array([r['lpips_alex'] + .5*r['dists'] for r in hist])
            trajectories.append({'image': name, 'initial': losses[0], 'min': losses.min(),
                                 'updates_before_min': int(losses.argmin()), 'last_logged': losses[-1],
                                 'last_minus_first_perceptual': perceptual[-1] - perceptual[0]})
    report = {'trajectories_zero': trajectories}
    for series, items in dataset.items():
        rows = [r for _, _, r in items]
        report[series] = {'by_image': rows, 'summary': summarize(rows)}
        title = 'OneDC Oracle  /  ' + ('zero initialization' if series == 'zero' else 'selected per image')
        for dark in (False, True):
            draw_maps(items, args.output / (series + ('-dark' if dark else '') + '.png'), title, dark)
        print(series, json.dumps(report[series]['summary']))
    print('Loss increased:', sum(r['last_logged'] > r['initial'] for r in trajectories),
          'Perception increased:', sum(r['last_minus_first_perceptual'] > 0 for r in trajectories))
    with (args.output / 'summary.json').open('x') as stream:
        json.dump(report, stream, allow_nan=False, indent=2)


if __name__ == '__main__':
    main()
