#!/usr/bin/env python3
"""Exact post-hoc selection over Stage 42's 14 already decoded positions per arm.

Native is only a fallback for a subset with no feasible position. No codec or
wall-time experiment is run. The original full search must always be feasible.
"""
import argparse
import importlib.util
import math
from pathlib import Path
import random
from statistics import mean


SPEC = importlib.util.spec_from_file_location('audit42', Path(__file__).with_name('42_onedc_results.py'))
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)

GLOBAL, SPATIAL = audit.GLOBAL, 'R14_BM_231'
BUDGETS = (1, 2, 4, 8, 14)
N = 14
# Pin the reviewed completion manifests as well as checking their record hashes
# with the original auditor: k < 14 depends on non-winners too.
DIGESTS = {
    'summary.json': '72dac4d54e80090835f5b42fb4cf0d91205a916cec5d706e7aa53cec18a82daf',
    '1.8/complete.json': '66f60ecb9b58dbcfc886535df51f24def8cedb3c21890b2f9ef98f529e292b42',
    '2.9/complete.json': '81512ae4e06c7574df82e538c45c932401a9b600d5b2c94d9fd6000604034f37',
    '4.6/complete.json': '5a5f2dd1edfabdf9cc3548694badc9b0449aa5655cec81897965e7d91d20218c',
}


def winner_key(c):
    return (c[audit.J], abs(c['byte_error']), c['cand_idx'], abs(c['scale_q8']), c['scale_q8'])


def replay(search, native_j):
    """Return k -> (expected J, probability of Native), without deduplicating slots."""
    candidates = search['candidates']
    audit.require(len(candidates) == N, 'Expected 14 decoded positions')
    # load_archive has verified every feasibility flag against actual bytes.
    ranked = sorted((c for c in candidates if c['feasible']), key=winner_key)
    audit.require(ranked and all(search[key] == v for key, v in ranked[0].items()),
                  'Full-budget winner missing or inconsistent')
    result = {}
    for k in BUDGETS:
        total = math.comb(N, k)
        empty = math.comb(N - len(ranked), k)
        # Rank i wins iff included and all i better positions are excluded.
        # The other k-1 positions may include infeasible ones.
        counts = [math.comb(N - i - 1, k - 1) for i in range(len(ranked))]
        audit.require(sum(counts) + empty == total, 'Incomplete subset partition')
        scores = [count * c[audit.J] for count, c in zip(counts, ranked)]
        result[k] = (math.fsum([empty * native_j, *scores]) / total, empty / total)
    audit.require(result[N] == (search[audit.J], 0), 'Full-budget replay mismatch')
    return result


def average(rows):
    return {field: mean(row[field] for row in rows) for field in rows[0]}


def source_means(rate_rows):
    """Pair at each rate, then collapse the three repeated measures per source."""
    samples = {k: [] for k in BUDGETS}
    for rows in rate_rows:
        g, s = (replay(rows[arm], rows['Native'][audit.J]) for arm in (GLOBAL, SPATIAL))
        for k in BUDGETS:
            gj, gp = g[k]
            sj, sp = s[k]
            samples[k].append(dict(global_j=gj, spatial_j=sj, delta=sj - gj,
                                   global_fallback=gp, spatial_fallback=sp))
    return {k: average(rows) for k, rows in samples.items()}


def bootstrap95(strata):
    """Reuse Stage 42's source order, paired resampling and endpoint convention."""
    rng = random.Random(42000)
    draws = []
    for _ in range(10000):
        means = [sum(group[rng.randrange(30)] for _ in range(30)) / 30 for group in strata]
        draws.append(sum(means) / 2)
    draws.sort()
    return [draws[250], draws[9750]]


def analyze(archive):
    for name, digest in DIGESTS.items():
        audit.require(audit.sha((archive / 'results' / name).read_bytes()) == digest,
                      f'Unexpected Stage 42 file: {name}')
    records, summary = audit.load_archive(archive)
    keys = sorted(records[audit.RATES[0]])
    audit.require(all(sorted(records[r]) == keys for r in audit.RATES) and
                  all(sum(ds == d for ds, _ in keys) == 30 for d in audit.STRATA),
                  'Expected the same 30 + 30 sources at all three rates')
    sources = {key: source_means(records[r][key] for r in audit.RATES) for key in keys}
    results = {}
    for k in BUDGETS:
        groups = [[sources[key][k] for key in keys if key[0] == ds] for ds in audit.STRATA]
        deltas = [[row['delta'] for row in group] for group in groups]
        results[k] = dict(average([average(group) for group in groups]),
                          wins=sum(x < 0 for group in deltas for x in group),
                          bootstrap95=bootstrap95(deltas))
    full = results[N]
    official = summary['primary'][SPATIAL]
    audit.require(all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(
        [full['delta'], *full['bootstrap95']], [official['mean_delta'], *official['bootstrap95']])),
        'k=14 does not reproduce the frozen Stage 42 mean and CI')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Stage 42 directory containing inputs/ and results/')
    args = parser.parse_args()
    try:
        results = analyze(args.archive)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f'Offline: G={GLOBAL}, S={SPATIAL}; 60 sources x 3 rates; k=14 winners, mean and CI verified.')
    print(' k    E[J_G]     E[J_S]   delta(S-G)      paired 95% CI          wins/60    P(Native G/S)')
    for k, row in results.items():
        lo, hi = row['bootstrap95']
        print(f"{k:2}  {row['global_j']:.8f}  {row['spatial_j']:.8f}  {row['delta']:+.8f}  "
              f"[{lo:+.8f}, {hi:+.8f}]    {row['wins']:2}/60    "
              f"{row['global_fallback']:7.3%} / {row['spatial_fallback']:7.3%}")


if __name__ == '__main__':
    main()
