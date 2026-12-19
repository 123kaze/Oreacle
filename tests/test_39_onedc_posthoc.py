"""Stage 39 post hoc replay tests. No GPU or codec is used."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'src/39_onedc_posthoc.py'
SPEC = importlib.util.spec_from_file_location('posthoc39', SCRIPT)
posthoc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(posthoc)


class SubsetTests(unittest.TestCase):
    def test_exact_subset_expectation_matches_enumeration(self):
        gains = [-0.1, 0.3, -0.2, 0.5, 0.0, 0.7, -0.4, 0.2, -0.3, 0.6, 0.1, -0.5, 0.4, 0.8]
        templates = gains[1:]
        for total in range(2, 15):
            q = total - 1
            values = [max(gains[0], *(templates[i] for i in indexes))
                      for indexes in __import__('itertools').combinations(range(13), q)]
            self.assertAlmostEqual(posthoc.subset_expectation(gains, total), sum(values)/len(values), places=14)

    def test_subset_bounds(self):
        gains = [-0.1] + [0.01 * i for i in range(1, 14)]
        self.assertAlmostEqual(posthoc.subset_expectation(gains, 14), max(gains))
        self.assertGreaterEqual(posthoc.subset_expectation(gains, 2), gains[0])


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = ROOT / 'outputs/results/stage38-audit-9dfa86d8'
        if not (cls.bundle / 'SHA256SUMS').is_file():
            raise unittest.SkipTest('Stage 38 audit bundle is not present')
        cls.audit = posthoc.load_recompute(cls.bundle)

    def test_all_frozen_records_and_candidate_decisions_validate(self):
        records = posthoc.verify_bundle(self.bundle, self.audit)
        per = posthoc.summarize(records)
        self.assertEqual(sum(map(len, per.values())), 95)
        self.assertEqual(len(records), 285)
        for ds in posthoc.DATASETS:
            for image in per[ds].values():
                for rate in map(float, posthoc.RATES):
                    methods = image[rate]['methods']
                    self.assertIn(methods['Base3R']['cand_idx'], (0, 1, 2))
                    self.assertIn(methods['Base3S']['cand_idx'], (0, 1, 2))
                    self.assertNotIn(methods['R14']['cand_idx'], (1, 2))
                    self.assertNotIn(methods['S14']['cand_idx'], (1, 2))

    def test_full_run_reproduces_locked_effects_and_marks_scope(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / 'stage39'
            posthoc.run(self.bundle, out, draws=100)
            import csv
            import json
            with (out / 'stage39_bd.csv').open(newline='') as f:
                rows = list(csv.DictReader(f))
            row = next(r for r in rows if r['dataset'] == 'Macro' and r['candidate'] == 'R14'
                       and r['reference'] == 'Native' and r['metric'] == 'dists')
            self.assertAlmostEqual(float(row['pchip_pct']), -13.0092689, places=6)
            with (out / 'stage39_manifest.json').open() as f:
                manifest = json.load(f)
            self.assertTrue(manifest['no_codec_execution'])
            self.assertTrue(manifest['no_retraining'])
            self.assertTrue(manifest['no_new_stream_verification'])
            self.assertEqual(manifest['draws'], 100)
            with (out / 'stage39_per_image.csv').open(newline='') as f:
                self.assertEqual(len(list(csv.DictReader(f))), 95*3*13)


if __name__ == '__main__':
    unittest.main()
