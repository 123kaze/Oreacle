"""CPU-only checks for Stage 42b; no codec or file writes."""
import importlib.util
from itertools import combinations
from pathlib import Path
from statistics import mean
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('selection42b', ROOT / 'src/42b_onedc_selection_budget.py')
budget = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(budget)
ARCHIVE = ROOT / 'outputs/results/stage42-budget-v1-20261219-kkJq9Z'
J = 'rd_stream_total'


def candidate(scale, score, error, rgb='same'):
    return {J: score, 'byte_error': error, 'feasible': abs(error) <= 8,
            'cand_idx': 0, 'scale_q8': scale, 'rgb8_sha256': rgb}


class ReplayTests(unittest.TestCase):
    def test_exact_against_all_subsets_including_infeasible_and_repeated_rgb(self):
        # Native beats every feasible score but must not compete with one.
        native = 0.15
        slots = [candidate(i, 0.05, 9) for i in range(10)]
        slots += [candidate(10, 0.8, -8), candidate(11, 0.8, -8),
                  candidate(12, 0.6, 8, 'other'), candidate(13, 0.3, 1, 'best')]
        search = dict(slots[-1], candidates=slots)
        result = budget.replay(search, native)
        self.assertEqual(tuple(result), (1, 2, 4, 8, 14))
        for k, (score, fallback) in result.items():
            with self.subTest(k=k):
                scores = [min((c[J] for c in subset if abs(c['byte_error']) <= 8), default=native)
                          for subset in combinations(slots, k)]
                self.assertAlmostEqual(score, mean(scores), places=14)
                self.assertAlmostEqual(fallback, scores.count(native) / len(scores), places=14)

    def test_full_budget_requires_original_tie_winner(self):
        slots = [candidate(i, 0.4, 1) for i in range(1, 14)] + [candidate(-1, 0.4, 1)]
        correct = budget.replay(dict(slots[-1], candidates=slots), 0.2)
        self.assertEqual(correct[14], (0.4, 0))
        with self.assertRaisesRegex(ValueError, 'winner'):
            budget.replay(dict(slots[0], candidates=slots), 0.2)

    def test_incomplete_or_infeasible_full_pool_is_not_a_native_result(self):
        for n in (13, 14):
            slots = [candidate(i, 0.2, -9) for i in range(n)]
            with self.subTest(n=n), self.assertRaises(ValueError):
                budget.replay(dict(slots[0], candidates=slots), 0.1)

    def test_pair_rates_before_source_win(self):
        def arm(score):
            slots = [candidate(i, score, 0) for i in range(14)]
            return dict(slots[0], candidates=slots)

        rates = [{'Native': {J: 0.2}, 'Global14_BM': arm(0.5), 'R14_BM_231': arm(s)}
                 for s in (0.25, 0.25, 1.25)]
        for row in budget.source_means(rates).values():
            self.assertAlmostEqual(row['delta'], 0.25 / 3)
            self.assertEqual(row['spatial_fallback'], 0)


@unittest.skipUnless(ARCHIVE.is_dir(), 'Local Stage 42 archive not present')
class ArchiveTests(unittest.TestCase):
    def test_paired_curve_and_frozen_primary(self):
        results = budget.analyze(ARCHIVE)
        # Empty counts from direct enumeration over all 180 records per arm.
        for k, n, g, s, wins in [(1, 2520, 1824, 470, 23), (2, 16380, 8923, 1443, 36),
                                 (4, 180180, 57614, 4087, 55), (8, 540540, 51441, 1089, 59),
                                 (14, 180, 0, 0, 60)]:
            with self.subTest(k=k):
                row = results[k]
                self.assertAlmostEqual(row['global_fallback'], g / n)
                self.assertAlmostEqual(row['spatial_fallback'], s / n)
                self.assertEqual(row['wins'], wins)
        self.assertAlmostEqual(results[14]['delta'], -0.004267386129430695, places=12)
        lo, hi = results[14]['bootstrap95']
        self.assertAlmostEqual(lo, -0.004941652197444285, places=12)
        self.assertAlmostEqual(hi, -0.003583126396461329, places=12)


if __name__ == '__main__':
    unittest.main()
