"""Stage 38: fixed full-image sources and three-point distortion-domain BD-rate.

OneDC development exclusions, by **source** even when only a crop was scored:
0801–0802 (19, archived calibration-run baseline-metrics.json), 0803–0822
(20/22 calibration.log and 22 CALIBRATION), 0823–0830 (23 ORACLE_IMAGES,
23/24/26 oracle logs), 0831–0850 (23 HEAD_IMAGES, Stage 30 selection notes,
34 full.log and 35C/D logs). Later action-bank splits use DIV2K *train*.
This is an audit of available OneDC code/results, not proof of universal
non-exposure: unarchived runs are unknown and the separate DiffEIC Stage 21
fit path can evaluate all 100 validation images. Kodak also has prior POC uses.
"""

import hashlib
import json
import math
from pathlib import Path

from PIL import Image


KODAK_NAMES = tuple(f'kodim{i:02}.png' for i in range(1, 25))
DIV2K_VALID = tuple(f'{i:04}.png' for i in range(801, 901))
DIV2K_EXCLUDED = frozenset(f'{i:04}.png' for i in range(801, 851))
GEOMETRIES = ('native', 'center384')
# Rank names, not pixels, quality measurements, file order, or machine paths.
DIV2K_NAMES = tuple(sorted(sorted(
    set(DIV2K_VALID) - DIV2K_EXCLUDED,
    key=lambda name: hashlib.sha256(f'OneDC-38:{name}'.encode('ascii')).digest(),
)[:30]))


def _image(dataset, path):
    # Match 16_div2k_split.fingerprint, including the dimensions prefix.
    with Image.open(path) as image:
        if image.format != 'PNG':
            raise ValueError(f'Expected a PNG: {path}')
        width, height = image.size
        digest = hashlib.sha256(f'{width}x{height}:'.encode('ascii'))
        digest.update(image.convert('RGB').tobytes())
    return dict(dataset=dataset, name=path.name, path=str(path), width=width, height=height,
                rgb_sha256=digest.hexdigest())


def freeze(manifest, clic_dir):
    """Return 24 Kodak, 30 DIV2K validation and 41 CLIC rows in stable order.

    Supply a Stage 16 manifest and CLIC professional validation PNG directory.
    Trust the Stage 16 fingerprints of *unselected* images for overlap checks;
    decode every selected full PNG. CLIC provenance is the caller's responsibility.
    No writing, downloading, resampling, or replacement of missing candidates.
    """
    source = json.loads(Path(manifest).read_text(encoding='utf-8'))
    expected = {'train': tuple(f'{i:04}.png' for i in range(1, 801)),
                'calibration': DIV2K_VALID, 'test': KODAK_NAMES}
    splits = source.get('splits', {})
    if source.get('protocol') != 'DIV2K-HR-800-100/Kodak-24' or set(splits) != set(expected):
        raise ValueError('Expected the Stage 16 DIV2K/Kodak manifest')
    by_name, seen = {}, set()
    for split, names in expected.items():
        records = splits[split]
        if sorted(row['name'] for row in records) != list(names):
            raise ValueError(f'Unexpected Stage 16 names in {split}')
        for row in records:
            digest = row['rgb_sha256']
            if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError(f"Invalid Stage 16 hash: {row['name']}")
            if digest in seen:
                raise ValueError(f"Duplicate Stage 16 RGB: {row['name']}")
            seen.add(digest)
            by_name[row['name']] = row

    rows = []
    for dataset, names in (('Kodak', KODAK_NAMES), ('DIV2K', DIV2K_NAMES)):
        for name in names:
            row = by_name[name]
            path = Path(row['path']).resolve(strict=True)
            entry = _image(dataset, path)
            if any(entry[k] != row[k] for k in ('name', 'width', 'height', 'rgb_sha256')):
                raise ValueError(f'Stage 16 source changed: {name}')
            if dataset == 'Kodak' and sorted((entry['width'], entry['height'])) != [512, 768]:
                raise ValueError(f'Unexpected Kodak dimensions: {name}')
            rows.append(entry)

    # The public validation zip contains AppleDouble ._*.png files in __MACOSX.
    root = Path(clic_dir).resolve(strict=True)
    paths = sorted((p for p in root.rglob('*') if p.suffix.lower() == '.png' and p.is_file()
                    and not any(s.startswith('.') or s == '__MACOSX' for s in p.relative_to(root).parts)),
                   key=lambda p: p.name)
    if len(paths) != 41 or len({p.name for p in paths}) != 41:
        raise ValueError('Expected 41 distinctly named CLIC PNGs')
    for path in paths:
        entry = _image('CLIC', path)
        if entry['rgb_sha256'] in seen:
            raise ValueError(f'Duplicate CLIC or Stage 16 RGB: {path}')
        seen.add(entry['rgb_sha256'])
        rows.append(entry)
    return rows


def crop_rectangle(row, geometry):
    """Return the locked (x, y, width, height), with no resize or source replacement."""
    if geometry not in GEOMETRIES:
        raise ValueError(f'Unsupported geometry: {geometry}')
    width, height = row['width'], row['height']
    if geometry == 'native' or row['dataset'] == 'Kodak':
        return [0, 0, width, height]
    # The locked CLIC set includes a 384-pixel short edge. Use one fixed
    # rectangle for both non-Kodak datasets so no images are dropped.
    side = 384
    if min(width, height) < side:
        raise ValueError('Cannot use a 384 center crop on all sources')
    return [(width-side)//2, (height-side)//2, side, side]


def _curve(points):
    pairs = sorted((float(d), float(r)) for r, d in points)
    if len(pairs) != 3:
        raise ValueError('Expected exactly three (bpp, distortion) points')
    if any(not (math.isfinite(d) and math.isfinite(r) and r > 0) for d, r in pairs):
        raise ValueError('Expected finite values and strictly positive bpp')
    if any(d0 >= d1 or r0 <= r1 for (d0, r0), (d1, r1) in zip(pairs, pairs[1:])):
        raise ValueError('Distortion must strictly decrease with increasing bpp')
    return [d for d, _ in pairs], [math.log(r) for _, r in pairs]


def _mean_logs(curve, lo, hi):
    """Mean PCHIP and piecewise-linear log rates, clipped to common support."""
    x, y = curve
    h0, h1 = x[1] - x[0], x[2] - x[1]
    s0, s1 = (y[1] - y[0]) / h0, (y[2] - y[1]) / h1
    # PCHIP: weighted harmonic mean inside, limited one-sided slopes at
    # endpoints. Both secants are negative, so only a sign clip is needed.
    w0, w1 = 2 * h1 + h0, 2 * h0 + h1
    slopes = (min(0.0, (w1 * s0 - h0 * s1) / (h0 + h1)),
              (w0 + w1) / (w0 / s0 + w1 / s1),
              min(0.0, (w0 * s1 - h1 * s0) / (h0 + h1)))
    cubic = linear = 0.0
    for i, h in enumerate((h0, h1)):
        left, right = max(lo, x[i]), min(hi, x[i + 1])
        if right <= left:
            continue
        a, b = (left - x[i]) / h, (right - x[i]) / h
        dy = y[i + 1] - y[i]

        def hermite(t):
            return (y[i] + t * dy + t * (1 - t) *
                    ((1 - t) * (h * slopes[i] - dy) - t * (h * slopes[i + 1] - dy)))

        # Simpson's rule is exact on each individual clipped cubic segment.
        weight = (right - left) / (hi - lo)
        mid = (a + b) / 2
        cubic += weight * (hermite(a) + 4 * hermite(mid) + hermite(b)) / 6
        linear += weight * (y[i] + mid * dy)
    return cubic, linear


def bd_rate(reference, test):
    """Compare three (bpp, lower-is-better distortion) points per curve.

    Negative percentages mean test saves bits. Integrate log(bpp) over only
    the shared distortion interval; never extrapolate, smooth or drop points.
    Invalid curves have an explicit reason and null estimates, not NaNs/zeros.
    """
    result = dict(valid=False, reason=None, common_support=None,
                  pchip_pct=None, log_linear_pct=None, abs_gap_pp=None)
    try:
        ref, alt = _curve(reference), _curve(test)
        lo, hi = max(ref[0][0], alt[0][0]), min(ref[0][-1], alt[0][-1])
        if hi <= lo:
            raise ValueError('No positive-width common distortion support')
        result['common_support'] = [lo, hi]
        ref_logs, alt_logs = _mean_logs(ref, lo, hi), _mean_logs(alt, lo, hi)
        pchip, linear = (100 * math.expm1(b - a) for a, b in zip(ref_logs, alt_logs))
        if not (math.isfinite(pchip) and math.isfinite(linear)):
            raise ValueError('Non-finite BD-rate')
        result.update(valid=True, pchip_pct=pchip, log_linear_pct=linear, abs_gap_pp=abs(pchip - linear))
    except (ValueError, TypeError, ArithmeticError) as error:
        result['reason'] = str(error)
    return result
