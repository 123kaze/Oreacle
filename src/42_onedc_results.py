#!/usr/bin/env python3
"""Audit archived Stage 42 JSON and recompute the paired outcome and RD tables.

Requires only Python's standard library. The frozen GPU report validates the
saved streams; this offline analysis does not read streams or rerun the codec.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
LOCK = 'ce344daa92d6170ab2fc425f36bc64a84abf96cec8ec25667f3fe4e7d1c1ecb0'
STRATA = ('BSDS500', 'CLICMobile')
RATES = ('1.8', '2.9', '4.6')
GLOBAL = 'Global14_BM'
SPATIAL = tuple(f'R14_BM_{s}' for s in (231, 1231, 2231, 3231))
METHODS = ('Native', GLOBAL, *SPATIAL)
SLOTS = (0, *range(3, 16))
J = 'rd_stream_total'
METRICS = ('bpp', 'lpips', 'dists', 'psnr_db', 'ms_ssim', J)
TIMES = ('encode_sec', 'search_sec', 'decoder_audit_sec', 'decode_sec')
DIVERSITY = ('feasible_count', 'unique_feasible_rgb8', 'unique_probe_bodies', 'byte_error')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_score(row, rate, pixels, target, signaling, label):
    size = row['actual_bytes']
    require(all(math.isfinite(row[k]) for k in METRICS), f'Non-finite metric: {label}')
    require(row['width'] * row['height'] == row['valid_pixels'] == pixels and
            row['allocation_header_bytes'] == signaling and
            row['header_bytes'] == row['native_header_bytes'] + signaling and
            size == row['header_bytes'] + row['y_bytes'] + row['z_bytes'] and
            row['byte_error'] == size - target and size > 0 and
            math.isclose(row['bpp'], 8 * size / pixels, rel_tol=1e-12, abs_tol=1e-12) and
            math.isclose(row[J], row['lpips'] + row['dists'] + rate * row['bpp'],
                         rel_tol=1e-12, abs_tol=1e-12) and row['roundtrip_exact'] is True,
            f'Invalid bytes, rate, score or round trip: {label}')


def check_search(row, method, rate, pixels, target, label):
    probes, candidates = row['probe_candidates'], row['candidates']
    keys = [(p['slot'], p['scale_q8']) for p in probes]
    allowed_slots = (0,) if method == GLOBAL else SLOTS
    require(len(probes) == len(set(keys)) == row['probe_encodes'] == 210 and
            len(candidates) == row['replay_encodes'] == row['reconstructions'] == 14 and
            row['total_encode_calls'] == row['search_trials'] == 224 and
            row['decoder_audit_verified'] is True and row['audit_excluded_from_search_sec'] is True and
            all(slot in allowed_slots and -256 <= scale <= 256 for slot, scale in keys),
            f'Invalid budget or winner decode audit: {label}')
    nearest = sorted(probes, key=lambda p: (abs(p['bytes'] - target), p['slot'],
                                            abs(p['scale_q8']), p['scale_q8']))[:14]
    require([(c['cand_idx'], c['scale_q8'], c['actual_bytes']) for c in candidates] ==
            [(p['slot'], p['scale_q8'], p['bytes']) for p in nearest],
            f'Decoded candidates are not the nearest probes: {label}')
    for c in candidates:
        check_score(c, rate, pixels, target, 3, label)
        require(c['feasible'] == (abs(c['byte_error']) <= 8), f'Incorrect feasibility: {label}')
    feasible = [c for c in candidates if c['feasible']]
    require(len(feasible) == row['feasible_count'] > 0 and
            len({c['rgb8_sha256'] for c in feasible}) == row['unique_feasible_rgb8'] and
            len({c['rgb8_sha256'] for c in candidates}) == row['unique_rgb8'],
            f'Invalid candidate diversity: {label}')
    winner = min(feasible, key=lambda c: (c[J], abs(c['byte_error']), c['cand_idx'],
                                          abs(c['scale_q8']), c['scale_q8']))
    require(all(row[k] == v for k, v in winner.items()), f'Incorrect winning row: {label}')


def load_archive(archive):
    results = archive / 'results'
    lock = read(results / 'locked.json')
    manifest = archive / 'inputs/sources.json'
    summary = read(results / 'summary.json')
    require(sha(json.dumps(lock, sort_keys=True, allow_nan=False).encode()) == LOCK and
            summary['protocol'] == lock and list(lock['methods']) == list(METHODS) and
            tuple(lock['rates']) == RATES, 'Incorrect protocol lock')
    require(sha(manifest.read_bytes()) == lock['source_manifest_sha256'] and
            read(manifest)['images'] == lock['images'], 'Incorrect source manifest')
    sources = {(s['dataset'], s['name']): s for s in lock['images']}
    require(len(sources) == len({s['rgb_sha256'] for s in sources.values()}) == 60 and
            all(sum(ds == d for ds, _ in sources) == 30 for d in STRATA), 'Incorrect sources')
    records = {}
    for rate in RATES:
        group = results / rate
        paths = sorted(group.glob('*/*/record.json'))
        marker = read(group / 'complete.json')
        require(len(paths) == 60 and marker == dict(lock=LOCK, n=60,
                    records=sorted(sha(path.read_bytes()) for path in paths)),
                f'Invalid completion marker for {rate}')
        records[rate] = {}
        for path in paths:
            rec = read(path)
            ds, name = rec['source']['dataset'], rec['source']['name']
            require(path.parent.parent.name == ds and path.parent.name == Path(name).stem and
                    rec['source'] == sources.get((ds, name)) and rec['rate'] == float(rate) and
                    rec['lock'] == LOCK and tuple(rec['methods']) == METHODS,
                    f'Wrong source, rate or methods: {path}')
            rows = rec['methods']
            pixels = rec['source']['width'] * rec['source']['height']
            target = rows['Native']['actual_bytes']
            for method, row in rows.items():
                label = f'{path}: {method}'
                check_score(row, float(rate), pixels, target, 0 if method == 'Native' else 3, label)
                if method != 'Native':
                    check_search(row, method, float(rate), pixels, target, label)
            records[rate][ds, name] = rows
    return records, summary


def paired_primary(records, frozen_summary):
    output = {}
    for method in SPATIAL:
        paired = {ds: [mean(records[r][key][method][J] - records[r][key][GLOBAL][J]
                             for r in RATES)
                       for key in sorted(records[RATES[0]]) if key[0] == ds]
                  for ds in STRATA}
        rng = random.Random(42000)
        intervals = sorted(mean(mean(values[rng.randrange(30)] for _ in range(30))
                                for values in paired.values()) for _ in range(10000))
        estimate = mean(map(mean, paired.values()))
        interval = [intervals[250], intervals[9750]]
        official = frozen_summary['primary'][method]
        require(all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in
                    zip([estimate, *interval], [official['mean_delta'], *official['bootstrap95']])),
                f'Primary summary mismatch: {method}')
        output[method] = dict(mean_delta=estimate, bootstrap95=interval,
                              strata={ds: dict(mean_delta=mean(values), wins=sum(x < 0 for x in values),
                                               ties=sum(x == 0 for x in values))
                                      for ds, values in paired.items()})
    return output


def rate_table(records):
    table = {}
    for rate, group in records.items():
        table[rate] = {}
        for ds in STRATA:
            pairs = [rows for (d, _), rows in group.items() if d == ds]
            table[rate][ds] = {}
            for method in METHODS:
                samples = [rows[method] for rows in pairs]
                abs_means = {k: mean(row[k] for row in samples)
                             for k in (*METRICS, *TIMES, *DIVERSITY) if k in samples[0]}
                if method != 'Native':
                    ref = 'Native' if method == GLOBAL else GLOBAL
                    changes = {k: mean(p[method][k] - p[ref][k] for p in pairs) for k in METRICS}
                    abs_means.update(delta=changes,
                                     wins=sum(p[method][J] < p[ref][J] for p in pairs),
                                     ties=sum(p[method][J] == p[ref][J] for p in pairs),
                                     abs_byte_error_mean=mean(abs(row['byte_error']) for row in samples),
                                     max_abs_byte_error=max(abs(row['byte_error']) for row in samples),
                                     single_feasible_rgb8=sum(row['unique_feasible_rgb8'] == 1
                                                              for row in samples))
                table[rate][ds][method] = abs_means
    return table


def bd_table(table):
    path = ROOT / 'outputs/results/stage38-audit-9dfa86d8/recompute.py'
    spec = importlib.util.spec_from_file_location('stage38_integrator', path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    comparisons = [(GLOBAL, 'Native'), *((method, ref) for method in SPATIAL
                                          for ref in ('Native', GLOBAL))]
    output = []
    for method, ref in comparisons:
        for metric in ('lpips', 'dists'):
            strata = {}
            for ds in STRATA:
                base, test = [audit.fit([(table[r][ds][m]['bpp'], table[r][ds][m][metric])
                                         for r in RATES]) for m in (ref, method)]
                if base is None or test is None:
                    strata[ds] = dict(valid=False, reason='Non-monotone curve')
                    continue
                lo, hi = max(base[0][0], test[0][0]), min(base[-1][1], test[-1][1])
                if hi <= lo:
                    strata[ds] = dict(valid=False, reason='No common distortion support')
                    continue
                a, b = audit.integrate(test, lo, hi), audit.integrate(base, lo, hi)
                pchip, linear = (100 * math.expm1((x - y) / (hi - lo)) for x, y in zip(a, b))
                strata[ds] = dict(valid=True, common_support=[lo, hi], pchip_pct=pchip,
                                  log_linear_pct=linear)
            macro = ({k: mean(v[k] for v in strata.values()) for k in ('pchip_pct', 'log_linear_pct')}
                     if all(v['valid'] for v in strata.values()) else None)
            output.append(dict(method=method, reference=ref, metric=metric, strata=strata, macro=macro))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='directory containing inputs/ and results/')
    archive = parser.parse_args().archive
    records, frozen_summary = load_archive(archive)
    primary = paired_primary(records, frozen_summary)
    table = rate_table(records)
    print(json.dumps(dict(lock=LOCK, records=sum(map(len, records.values())),
                          primary=primary, rates=table, bd_rate=bd_table(table)),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
