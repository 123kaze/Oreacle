#!/usr/bin/env python3
"""Reproducible, CPU-only post hoc selection analysis of the Stage 38 audit bundle.

This replays decisions from already measured candidate rows. It does not encode,
decode, train, change candidate scales, or independently validate new streams.
All results are exploratory and use the Stage 38 test images.
"""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import random
import statistics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = ROOT / 'outputs/results/stage38-audit-9dfa86d8'
DEFAULT_OUT = ROOT / 'outputs/results/stage39-posthoc-v1'
DATASETS = {'Kodak': 24, 'DIV2K': 30, 'CLIC': 41}
RATES = ('1.8', '2.9', '4.6')
LOCK = '9dfa86d8c74f788af93725fbd79c047a09de67cad4df4b872b3422a16a3d4574'
SOURCE = '3b8ad614607d3d69de1938613555a231885a093ddc61bbfc4376ab5e6b9fb53f'
FIXED = [0, 6, 15, 8]
FIELDS = ('bpp', 'lpips', 'dists', 'rd_stream_total', 'psnr_db', 'ms_ssim')
STRATEGIES = ('Native', 'Uniform3', 'Base3R', 'Base3S', 'R14', 'S14', 'R16', 'S16',
              'Fixed4', 'R16_LPIPS', 'R16_DISTS', 'S16_LPIPS', 'S16_DISTS')
BOOT_PAIRS = (('R14', 'Native'), ('R16', 'Base3R'), ('S16', 'Base3S'),
              ('R16', 'Native'), ('S16', 'Native'))


def load_recompute(bundle):
    path = bundle / 'recompute.py'
    if not path.is_file():
        raise ValueError(f'Missing standalone Stage 38 auditor: {path}')
    spec = importlib.util.spec_from_file_location('stage38_recompute', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_bundle(bundle, audit):
    manifest = bundle / 'SHA256SUMS'
    if not manifest.is_file():
        raise ValueError('Missing SHA256SUMS')
    seen = set()
    for line in manifest.read_text(encoding='utf-8').splitlines():
        digest, rel = line.split('  ', 1)
        path = bundle / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'SHA256 mismatch or missing file: {rel}')
        seen.add(rel)
    if len(seen) != 295:
        raise ValueError(f'Expected 295 manifest entries, found {len(seen)}')
    audit.load_records(bundle)
    records = {}
    for path in sorted((bundle / 'records').glob('*/*/*/record.json')):
        rec = json.loads(path.read_text(encoding='utf-8'))
        source = rec['source']
        if rec['lock'] != LOCK or source['dataset'] not in DATASETS:
            raise ValueError(f'Unexpected lock or dataset: {path}')
        if source['crop_xywh'] != [0, 0, source['width'], source['height']]:
            raise ValueError(f'Unexpected crop: {path}')
        key = (source['dataset'], source['name'], float(rec['rate']))
        if key in records:
            raise ValueError(f'Duplicate record: {key}')
        records[key] = derive(rec)
    if len(records) != 285:
        raise ValueError(f'Expected 285 records, found {len(records)}')
    return records


def choose(rows, field='rd_stream_total', rate=None):
    return min(rows, key=lambda row: (row[field] + (rate or 0.0) * row['bpp'], row['cand_idx']))


def same_measurement(left, right, label):
    for key in ('cand_idx', 'scale_q8', 'actual_bytes', 'bpp', 'lpips', 'dists',
                'rd_stream_total', 'psnr_db', 'ms_ssim'):
        if left[key] != right[key]:
            if key in ('lpips', 'dists', 'rd_stream_total', 'psnr_db', 'ms_ssim') and abs(left[key]-right[key]) <= 1.3e-5:
                continue
            raise ValueError(f'{label}: winner mismatch in {key}')


def derive(rec):
    rate = float(rec['rate'])
    methods = rec['methods']
    native = methods['Native']
    rrows = methods['R16']['candidates']
    srows = methods['S16']['candidates']
    for label, rows in (('R16', rrows), ('S16', srows)):
        if len(rows) != 16 or [x['cand_idx'] for x in rows] != list(range(16)):
            raise ValueError(f'Incomplete {label} candidate records')
        for row in rows:
            if not row['roundtrip_exact'] or row['allocation_header_bytes'] != 3:
                raise ValueError(f'Invalid measured candidate {label}/{row["cand_idx"]}')
            pixels = row['width'] * row['height']
            if row['valid_pixels'] != pixels or row['bpp'] != 8*row['actual_bytes']/pixels:
                raise ValueError(f'Invalid rate arithmetic {label}/{row["cand_idx"]}')
            objective = row['lpips'] + row['dists'] + rate*row['bpp']
            if abs(objective-row['rd_stream_total']) > 1e-9:
                raise ValueError(f'Invalid stored objective {label}/{row["cand_idx"]}')
    if [int(x['cand_idx']) for x in methods['Fixed4']['candidates']] != FIXED:
        raise ValueError('Unexpected Fixed4 candidate set')
    rbest, sbest = choose(rrows), choose(srows)
    same_measurement(rbest, methods['R16'], 'R16')
    same_measurement(sbest, methods['S16'], 'S16')
    fixed = choose(methods['Fixed4']['candidates'])
    same_measurement(fixed, methods['Fixed4'], 'Fixed4')
    variants = {
        'Native': native,
        'Uniform3': rrows[0],
        'Base3R': choose(rrows[:3]),
        'Base3S': choose(srows[:3]),
        'R14': choose(rrows[:1] + rrows[3:]),
        'S14': choose(srows[:1] + srows[3:]),
        'R16': rbest,
        'S16': sbest,
        'Fixed4': fixed,
        'R16_LPIPS': choose(rrows, 'lpips', rate),
        'R16_DISTS': choose(rrows, 'dists', rate),
        'S16_LPIPS': choose(srows, 'lpips', rate),
        'S16_DISTS': choose(srows, 'dists', rate),
    }
    return {'source': rec['source'], 'rate': rate, 'methods': variants,
            'candidates': {'R': rrows, 'S': srows}}


def summarize(records):
    per = {ds: {} for ds in DATASETS}
    for (ds, name, rate), row in records.items():
        per[ds].setdefault(name, {})[rate] = row
    for ds, n in DATASETS.items():
        if len(per[ds]) != n or any(set(v) != {float(x) for x in RATES} for v in per[ds].values()):
            raise ValueError(f'Incomplete source/rate strata for {ds}')
        for values in per[ds].values():
            fingerprints = {values[r]['source']['rgb_sha256'] for r in values}
            if len(fingerprints) != 1:
                raise ValueError(f'Source fingerprint changes across rates in {ds}')
    return per


def bd_pair(reference, test, metric, audit):
    ref = audit.fit([(x['bpp'], x[metric]) for x in reference])
    alt = audit.fit([(x['bpp'], x[metric]) for x in test])
    if ref is None or alt is None:
        return None
    lo, hi = max(ref[0][0], alt[0][0]), min(ref[-1][1], alt[-1][1])
    if hi <= lo:
        return None
    base = audit.integrate(ref, lo, hi)
    candidate = audit.integrate(alt, lo, hi)
    return tuple(100*math.expm1((b-a)/(hi-lo)) for a, b in zip(base, candidate))


def mean_curve(images, strategy, metric):
    result = []
    for rate in map(float, RATES):
        rows = [v[rate]['methods'][strategy] for v in images.values()]
        result.append({field: math.fsum(row[field] for row in rows)/len(rows)
                       for field in ('bpp', metric)})
    return result


def point_tables(per, audit):
    bd_rows = []
    comparisons = [('Base3R', 'Native'), ('Base3S', 'Native'), ('R14', 'Native'),
                   ('S14', 'Native'), ('R16', 'Native'), ('S16', 'Native'),
                   ('Fixed4', 'Native'), ('R16', 'Base3R'), ('S16', 'Base3S'),
                   ('R16', 'S16'), ('S16', 'R16'),
                   ('R16_LPIPS', 'Native'), ('R16_DISTS', 'Native'),
                   ('S16_LPIPS', 'Native'), ('S16_DISTS', 'Native')]
    for ds, images in per.items():
        for candidate, reference in comparisons:
            for metric in ('lpips', 'dists'):
                value = bd_pair(mean_curve(images, reference, metric),
                                mean_curve(images, candidate, metric), metric, audit)
                bd_rows.append(dict(dataset=ds, candidate=candidate, reference=reference,
                                    metric=metric, valid=value is not None,
                                    pchip_pct=None if value is None else value[0],
                                    log_linear_pct=None if value is None else value[1]))
    for candidate, reference in comparisons:
        for metric in ('lpips', 'dists'):
            vals = [r for r in bd_rows if r['dataset'] in DATASETS and r['candidate'] == candidate
                    and r['reference'] == reference and r['metric'] == metric]
            valid = len(vals) == 3 and all(r['valid'] for r in vals)
            bd_rows.append(dict(dataset='Macro', candidate=candidate, reference=reference,
                                metric=metric, valid=valid,
                                pchip_pct=statistics.fmean(r['pchip_pct'] for r in vals) if valid else None,
                                log_linear_pct=statistics.fmean(r['log_linear_pct'] for r in vals) if valid else None))
    return bd_rows


def candidate_tables(per):
    out = []
    for bank in ('R', 'S'):
        for k in range(16):
            gains, wins, lp, di, rates = [], 0, [], [], []
            slot = None
            for images in per.values():
                for src in images.values():
                    for rate in map(float, RATES):
                        rec = src[rate]
                        cand = rec['candidates'][bank][k]
                        native = rec['methods']['Native']
                        slot = cand['slot_name']
                        gains.append(native['rd_stream_total']-cand['rd_stream_total'])
                        wins += cand['cand_idx'] == choose(rec['candidates'][bank])['cand_idx']
                        lp.append(cand['lpips']); di.append(cand['dists']); rates.append(cand['bpp'])
            out.append(dict(bank=bank, cand_idx=k, slot_name=slot, n=len(gains),
                            mean_j_gain=statistics.fmean(gains), selected_as_bank_winner= wins,
                            mean_lpips=statistics.fmean(lp), mean_dists=statistics.fmean(di),
                            mean_bpp=statistics.fmean(rates)))
    return out


def subset_expectation(gains, total_candidates):
    """Exact expected max gain for Uniform plus a uniform subset of R's 13 templates."""
    if len(gains) != 14 or not 2 <= total_candidates <= 14:
        raise ValueError('Expected gains [uniform, 13 templates] and 2..14 candidates')
    q = total_candidates-1
    ordered = sorted(gains[1:], reverse=True)
    denom = math.comb(13, q)
    result = 0.0
    for rank in range(13-q+1):
        prob = math.comb(12-rank, q-1)/denom
        result += prob*max(gains[0], ordered[rank])
    return result


def adaptivity_tables(per):
    rows, subset_sums, full_sum = [], {k: [] for k in (2, 4, 8, 14)}, []
    for bank in ('R', 'S'):
        for ds, images in per.items():
            for rate in map(float, RATES):
                recs = [src[rate] for src in images.values()]
                gains = [[rec['methods']['Native']['rd_stream_total']-c['rd_stream_total']
                          for c in rec['candidates'][bank]] for rec in recs]
                fixed = [statistics.fmean(row[k] for row in gains) for k in range(16)]
                adapt = statistics.fmean(max(row) for row in gains)-max(fixed)
                rows.append(dict(bank=bank, dataset=ds, rate=rate, n=len(recs),
                                 best_fixed_slot=max(range(16), key=lambda k: (fixed[k], -k)),
                                 best_fixed_mean_gain=max(fixed), mean_per_item_oracle_gain=statistics.fmean(max(x) for x in gains),
                                 adaptivity_gap=adapt))
        if bank == 'R':
            for images in per.values():
                for src in images.values():
                    for rate in map(float, RATES):
                        rec = src[rate]
                        native = rec['methods']['Native']['rd_stream_total']
                        gains = [native-c['rd_stream_total'] for c in rec['candidates']['R']]
                        full_sum.append(max(gains))
                        for k in subset_sums:
                            subset_sums[k].append(subset_expectation(gains[:1]+gains[3:], k))
    full = statistics.fmean(full_sum)
    subset = [dict(total_candidates=k, mean_j_gain=statistics.fmean(v),
                   fraction_of_R16_gain=statistics.fmean(v)/full if full else None,
                   n=len(v), evaluation='Exact average over all equal-size subsets; not a measured runtime')
              for k, v in subset_sums.items()]
    return rows, subset


def cross_metric_summary(per):
    rows = []
    for bank in ('R16', 'S16'):
        for target in ('LPIPS', 'DISTS'):
            strategy = f'{bank}_{target}'
            lp = []; di = []
            for images in per.values():
                for src in images.values():
                    for rate in map(float, RATES):
                        row = src[rate]['methods'][strategy]
                        lp.append(row['lpips']); di.append(row['dists'])
            rows.append(dict(bank=bank, selection_distortion=target,
                             mean_lpips=statistics.fmean(lp), mean_dists=statistics.fmean(di),
                             n_image_rate=len(lp)))
    return rows


def bootstrap(per, audit, draws=10000):
    """Paired image bootstrap, reusing each dataset's draws across comparisons."""
    comparisons = [(*pair, metric) for pair in BOOT_PAIRS for metric in ('lpips', 'dists')]
    comparisons += [('R16_minus_S16', 'Native', metric) for metric in ('lpips', 'dists')]
    point_rows = {(r['dataset'], r['candidate'], r['reference'], r['metric']): r
                  for r in point_tables(per, audit) if r['dataset'] != 'Macro'}
    values = {key: {} for key in comparisons}
    for group, (ds, n) in enumerate(DATASETS.items()):
        names = sorted(per[ds])
        rng = random.Random(38000+group)
        samples = {key: [] for key in comparisons}
        strategies = set(itertools.chain.from_iterable(BOOT_PAIRS))
        for _ in range(draws):
            indexes = [int(n*rng.random()) for _ in range(n)]
            curves = {}
            for strategy in strategies:
                for metric in ('lpips', 'dists'):
                    curve = []
                    for rate in map(float, RATES):
                        rows = [per[ds][names[i]][rate]['methods'][strategy] for i in indexes]
                        curve.append({'bpp': math.fsum(r['bpp'] for r in rows)/n,
                                      metric: math.fsum(r[metric] for r in rows)/n})
                    curves[strategy, metric] = curve
            for candidate, reference, metric in comparisons:
                if candidate == 'R16_minus_S16':
                    r = bd_pair(curves['Native', metric], curves['R16', metric], metric, audit)
                    s = bd_pair(curves['Native', metric], curves['S16', metric], metric, audit)
                    value = None if r is None or s is None else (r[0]-s[0], r[1]-s[1])
                else:
                    value = bd_pair(curves[reference, metric], curves[candidate, metric], metric, audit)
                samples[candidate, reference, metric].append(value)
        for key, samples_for_key in samples.items():
            valid = [x for x in samples_for_key if x is not None]
            if len(valid) != draws:
                raise ValueError(f'{ds} {key}: only {len(valid)}/{draws} valid bootstrap draws')
            candidate, reference, metric = key
            if candidate == 'R16_minus_S16':
                r = point_rows[ds, 'R16', 'Native', metric]
                s = point_rows[ds, 'S16', 'Native', metric]
                estimate = (r['pchip_pct']-s['pchip_pct'],
                            r['log_linear_pct']-s['log_linear_pct'])
            else:
                point = point_rows[ds, candidate, reference, metric]
                estimate = (point['pchip_pct'], point['log_linear_pct'])
            values[key][ds] = {'estimate': estimate, 'draws': draws,
                               'pchip_samples': [x[0] for x in valid],
                               'log_linear_samples': [x[1] for x in valid]}
    for key, groups in values.items():
        macro_est = tuple(statistics.fmean(groups[ds]['estimate'][i] for ds in DATASETS)
                          for i in range(2))
        groups['Macro'] = {'estimate': macro_est, 'draws': draws}
        for interp, sample_key, index in (('pchip', 'pchip_samples', 0),
                                          ('log_linear', 'log_linear_samples', 1)):
            macro_samples = sorted(statistics.fmean(groups[ds][sample_key][j] for ds in DATASETS)
                                   for j in range(draws))
            groups['Macro'][interp] = {
                'estimate': macro_est[index],
                'ci95_low': audit.quantile(macro_samples, .025),
                'ci95_high': audit.quantile(macro_samples, .975),
                'draws': draws, 'valid_draws': draws}
        for ds in DATASETS:
            for interp, sample_key in (('pchip', 'pchip_samples'),
                                       ('log_linear', 'log_linear_samples')):
                ordered = sorted(groups[ds][sample_key])
                groups[ds][interp] = {
                    'estimate': groups[ds]['estimate'][0 if interp == 'pchip' else 1],
                    'ci95_low': audit.quantile(ordered, .025),
                    'ci95_high': audit.quantile(ordered, .975),
                    'draws': draws, 'valid_draws': len(ordered)}
            groups[ds].pop('pchip_samples')
            groups[ds].pop('log_linear_samples')
    return values


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path.name}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')


def run(bundle, out, draws):
    audit = load_recompute(bundle)
    records = verify_bundle(bundle, audit)
    per = summarize(records)
    out.mkdir(parents=True, exist_ok=True)
    bd_rows = point_tables(per, audit)
    candidate_rows = candidate_tables(per)
    adapt_rows, subset_rows = adaptivity_tables(per)
    metric_rows = cross_metric_summary(per)
    interval_rows = bootstrap(per, audit, draws)
    # Detailed source/rate strategy replay for auditability; no new codecs were run.
    image_rows = []
    for ds, images in per.items():
        for name, rates in sorted(images.items()):
            for rate in map(float, RATES):
                rec = rates[rate]
                for strategy, row in rec['methods'].items():
                    image_rows.append(dict(dataset=ds, name=name, rate=rate, strategy=strategy,
                                           **{key: row[key] for key in FIELDS},
                                           cand_idx=row.get('cand_idx'), slot_name=row.get('slot_name')))
    write_csv(out/'stage39_bd.csv', bd_rows)
    write_csv(out/'stage39_candidates.csv', candidate_rows)
    write_csv(out/'stage39_adaptivity.csv', adapt_rows)
    write_csv(out/'stage39_random_budget.csv', subset_rows)
    write_csv(out/'stage39_cross_metric.csv', metric_rows)
    interval_rows_flat = []
    for (candidate, reference, metric), groups in interval_rows.items():
        for ds, intervals in groups.items():
            for interpolation in ('pchip', 'log_linear'):
                interval_rows_flat.append(dict(dataset=ds, candidate=candidate, reference=reference,
                                               metric=metric, interpolation=interpolation,
                                               **intervals[interpolation]))
    write_csv(out/'stage39_bootstrap.csv', interval_rows_flat)
    write_csv(out/'stage39_per_image.csv', image_rows)
    manifest = dict(analysis='post hoc replay of measured Stage 38 candidate records',
                    no_codec_execution=True, no_retraining=True, no_new_stream_verification=True,
                    source_lock=LOCK, source_identity_sha256=SOURCE,
                    source_manifest_sha256=hashlib.sha256((bundle/'SHA256SUMS').read_bytes()).hexdigest(),
                    n_records=285, n_sources=95, rates=list(map(float, RATES)), draws=draws,
                    bootstrap='source-paired, stratified by dataset; same source index at all three rates and all methods',
                    bootstrap_seeds={ds:38000+i for i, ds in enumerate(DATASETS)},
                    caveat='Exploratory reanalysis on the Stage 38 test sources; subset-runtime values are not measured.',
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(out/'stage39_manifest.json', manifest)
    print(f'Validated 285 locked records; wrote six post hoc tables and manifest to {out}')
    print('No codec, model, or paid GPU server was used.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--draws', type=int, default=10000)
    args = parser.parse_args()
    if args.draws < 100:
        raise SystemExit('--draws must be at least 100')
    run(args.bundle.resolve(), args.out.resolve(), args.draws)


if __name__ == '__main__':
    main()
