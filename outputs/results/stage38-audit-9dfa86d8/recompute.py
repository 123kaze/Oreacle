#!/usr/bin/env python3
"""Independent Stage 38 reanalysis. Python 3.9+ standard library only.

Usage: python3 -I recompute.py [bundle_directory] > my_bd_ci.csv
Inputs: records/*/*/*/record.json. Published tables are checked AFTER estimation.
No network, GPU, source images, codec runtime, or external Python modules required.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys


RUN = '9dfa86d8c74f788af93725fbd79c047a09de67cad4df4b872b3422a16a3d4574'
SUMMARY = '3c2b280d8e737d03c13a85389733863ab9a930f662c7812edca641a418042603'
DATASETS = {'Kodak': 24, 'DIV2K': 30, 'CLIC': 41}
RATES = ('1.8', '2.9', '4.6')
METHODS = ('Native', 'Antithetic', 'M2', 'R16', 'S16', 'Fixed4')
METRICS = ('lpips', 'dists')
SEED = 38000
DRAWS = 10000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, float(b), rel_tol=1e-10, abs_tol=1e-10)


def load_records(root):
    data = {ds: {} for ds in DATASETS}
    files = sorted((root / 'records').glob('*/*/*/record.json'))
    require(len(files) == 285, 'Expected 285 record.json files')
    for path in files:
        rate, ds, stem, _ = path.relative_to(root / 'records').parts
        rec = json.loads(path.read_text(encoding='utf-8'))
        src = rec['source']
        name, w, h = src['name'], src['width'], src['height']
        require(rec['lock'] == RUN and ds in DATASETS and rate in RATES and
                rec['rate'] == float(rate) and ds == src['dataset'] and Path(name).stem == stem and
                src['crop_xywh'] == [0, 0, w, h] and set(rec['methods']) == set(METHODS), path)
        rates = data[ds].setdefault(name, {})
        require(rate not in rates, 'Duplicate record: ' + str(path))
        values = []
        for method in METHODS:
            row = rec['methods'][method]
            bpp = 8 * row['actual_bytes'] / (w*h)
            lp, di = row['lpips'], row['dists']
            header = 0 if method == 'Native' else 2 if method in ('M2', 'Antithetic') else 3
            require(row['actual_bytes'] > 0 and row['overhead'] == row['allocation_header_bytes'] == header
                    and row['valid_pixels'] == w*h and (row['width'], row['height']) == (w, h)
                    and row['roundtrip_exact'] and (header != 3 or row['independent_verified'])
                    and close(bpp, row['bpp']) and math.isfinite(lp + di)
                    and close(lp + di + float(rate)*bpp, row['rd_stream_total']), f'{path}: {method}')
            values.extend((bpp, lp, di))
        rates[rate] = (src, values)
    images = []
    for ds, n in DATASETS.items():
        require(len(data[ds]) == n, 'Incorrect number of images in ' + ds)
        for name, rates in data[ds].items():
            require(set(rates) == set(RATES), 'Incomplete rates for ' + name)
            src = rates[RATES[0]][0]
            require(all(rates[rate][0] == src for rate in RATES), 'Mismatched sources for ' + name)
            images.append({k: src[k] for k in ('dataset', 'name', 'width', 'height', 'rgb_sha256')})
    images.sort(key=lambda i: (i['dataset'], i['name']))
    digest = hashlib.sha256(json.dumps(images, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(digest == '3b8ad614607d3d69de1938613555a231885a093ddc61bbfc4376ab5e6b9fb53f',
            'Unexpected source fingerprints')
    return data


def fit(points):
    # Strictly decreasing distortion as rate increases; do not repair failed curves.
    pairs = sorted((x, math.log(bpp)) for bpp, x in points)
    (x0, y0), (x1, y1), (x2, y2) = pairs
    if not (x0 < x1 < x2 and y0 > y1 > y2):
        return None
    a, b = x1-x0, x2-x1
    u, v = (y1-y0)/a, (y2-y1)/b
    # PCHIP endpoint slopes (both secants negative) and weighted harmonic interior slope.
    d0 = min(0.0, u + a*(u-v)/(a+b))
    d2 = min(0.0, v + b*(v-u)/(a+b))
    d1 = 3*(a+b) / ((a+2*b)/u + (2*a+b)/v)
    return ((x0, x1, y0, u, d0, d1), (x1, x2, y1, v, d1, d2))


def integrate(curve, lo, hi):
    # Integrate each clipped cubic in the local coordinate z = x - left knot.
    cubic = linear = 0.0
    for left, right, y, slope, dl, dr in curve:
        z0, z1 = max(lo, left)-left, min(hi, right)-left
        if z1 <= z0:
            continue
        h = right-left
        c2 = (3*slope-2*dl-dr)/h
        c3 = (dl+dr-2*slope)/(h*h)
        cubic += (y*(z1-z0) + dl*(z1**2-z0**2)/2 + c2*(z1**3-z0**3)/3
                  + c3*(z1**4-z0**4)/4)
        linear += (z1-z0)*(y+slope*(z0+z1)/2)
    return cubic, linear


def estimates(means):
    out = {}
    for i, metric in enumerate(METRICS, 1):
        curves = [fit([(row[3*j], row[3*j+i]) for row in means]) for j in range(len(METHODS))]
        ref = curves[0]
        for method, test in zip(METHODS[1:], curves[1:]):
            key = (method, metric)
            out[key] = None
            if ref is None or test is None:
                continue
            lo, hi = max(ref[0][0], test[0][0]), min(ref[-1][1], test[-1][1])
            if hi <= lo:
                continue
            base, alt = integrate(ref, lo, hi), integrate(test, lo, hi)
            out[key] = tuple(100*math.expm1((a-b)/(hi-lo)) for a, b in zip(alt, base))
    return out


def quantile(values, q):
    index = q*(len(values)-1)
    i = math.floor(index)
    return values[i] + (index-i)*(values[math.ceil(index)]-values[i])


def interval(ds, key, point, draws):
    valid = [x for x in draws if x is not None]
    result = dict(dataset=ds, method=key[0], metric=key[1], reference='Native',
                  draws=len(draws), valid_draws=len(valid), invalid_draws=len(draws)-len(valid))
    for i, label in enumerate(('pchip', 'log_linear')):
        distribution = sorted(x[i] for x in valid)
        result[label+'_pct'] = point[i]
        for q, suffix in ((.025, 'low'), (.975, 'high')):
            result[label+'_ci95_'+suffix] = quantile(distribution, q) if distribution else None
    return result


def analyse(data):
    points, samples, aggregates = {}, {}, {}
    for group_index, (ds, n) in enumerate(DATASETS.items()):
        names = sorted(data[ds])
        columns = [list(zip(*(data[ds][name][rate][1] for name in names))) for rate in RATES]
        cols = [c for row in columns for c in row]
        base = [[math.fsum(c)/n for c in row] for row in columns]
        for rate, row in zip(RATES, base):
            for i, name in enumerate(METHODS):
                aggregates[ds, rate, name] = row[3*i:3*i+3]
        points[ds] = estimates(base)
        require(all(p is not None for p in points[ds].values()), 'Invalid dataset curve: ' + ds)
        samples[ds] = {k: [] for k in points[ds]}
        # Distinct fixed RNG stream for each stratum. A single set of indices is
        # shared by all methods, metrics and rates in each bootstrap replicate.
        rng = random.Random(SEED + group_index)
        for _ in range(DRAWS):
            ix = [int(n*rng.random()) for _ in range(n)]
            vals = [math.fsum(c[i] for i in ix)/n for c in cols]
            width = len(METHODS)*3
            est = estimates([vals[j:j+width] for j in range(0, len(vals), width)])
            for key, value in est.items():
                samples[ds][key].append(value)
    rows = [interval(ds, k, v, samples[ds][k]) for ds in DATASETS for k, v in points[ds].items()]
    # Macro = equal-weight mean of three dataset BD-rates, not a pooled RD curve.
    for key in points['Kodak']:
        def macro(triple):
            if any(x is None for x in triple):
                return None
            return tuple(math.fsum(v)/len(DATASETS) for v in zip(*triple))
        point = macro([points[ds][key] for ds in DATASETS])
        draws = [macro(group) for group in zip(*(samples[ds][key] for ds in DATASETS))]
        rows.append(interval('Macro', key, point, draws))
    return rows, aggregates


def compare(root, rows, aggregates):
    raw = (root/'summary.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SUMMARY, 'Unexpected summary digest')
    summary = json.loads(raw)
    require(summary['complete'] and not summary['missing'] and summary['lock'] == RUN, 'Incomplete summary')
    with (root/'rate_points.csv').open(encoding='utf-8', newline='') as f:
        rates = list(csv.DictReader(f))
    require(len(rates) == len(aggregates) == 54, 'Expected 54 rate points')
    for r in rates:
        key = (r['dataset'], r['rate'], r['method'])
        actual = aggregates.pop(key)
        require(all(close(v, r[k]) for k, v in zip(('bpp','lpips','dists'), actual)), key)
    with (root/'bd_vs_native.csv').open(encoding='utf-8', newline='') as f:
        table = {(r['dataset'],r['method'],r['metric']):r for r in csv.DictReader(f)}
    require(len(table) == 30, 'Expected 30 BD-rate comparisons')
    for r in rows:
        ds, method, metric = r['dataset'], r['method'], r['metric']
        if ds == 'Macro':
            continue
        saved = summary['datasets'][ds]['bd_vs_native'][method][metric]
        for col in ('pchip_pct', 'log_linear_pct'):
            require(close(r[col], saved[col]) and close(r[col], table[ds,method,metric][col]),
                    f'BD mismatch: {ds} {method} {metric} {col}')
    print('Verified 285 records, 54 rate points and all 30 BD comparisons.', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', nargs='?', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    data = load_records(args.bundle)
    rows, means = analyse(data)
    compare(args.bundle, rows, means)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
