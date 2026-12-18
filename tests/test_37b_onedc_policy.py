"""CPU checks. Historical records validate replay; synthetic probes are not experiment results."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('policy', ROOT/'src/37b_onedc_policy.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
c = p.c


class DeploymentTests(unittest.TestCase):
    def test_candidate_subset_gauge_and_feature_isolation(self):
        torch.manual_seed(231)
        shared = torch.randn(16, len(c.SHARED))
        data = {'shared': shared, 's0': torch.randn(16, len(c.HARD)), 'rd_stream_total': torch.rand(16)}
        before = p.matrix(data, 's0')
        data['rd_stream_total'].fill_(float('nan'))
        self.assertTrue(torch.equal(before, p.matrix(data, 's0')))
        self.assertTrue(torch.equal(p.matrix(data, 'shared'), shared - shared[:1]))
        self.assertFalse(before[0].any())
        scores = torch.arange(16, dtype=torch.float32)
        self.assertEqual(p.safe(scores), [0, 15, 14, 13])
        self.assertEqual(p.safe(scores*0), [0, 1, 2, 3])

    def test_actual_probe_scales_independent_of_slots(self):
        calls = []
        exp = type('Experiment', (), {'ref': torch.empty(1), 'target': 128})()

        def encode(exp, bank, k, scale):
            calls.append((k, scale))
            return bytes(max(1, exp.target+13-scale)), {'scale': scale}

        def hard(exp, trace, anchor, h, sigma):
            self.assertEqual(trace['scale'], anchor['scale'])
            return torch.zeros(len(c.HARD))

        with patch.object(c, 'encode_probe', new=encode), patch.object(c, 'hard_features', new=hard), \
                patch.object(c, 'shared', return_value=(torch.zeros(16, len(c.SHARED)), None, None)):
            _, scales, _ = c.features(exp, None)
        self.assertEqual(scales['matched']['scale_q8'], 13)
        self.assertEqual(calls[:16], [(k, 0) for k in range(16)])
        self.assertEqual(calls[-16:], [(k, 13) for k in range(16)])
        self.assertTrue(all(k == 0 for k, _ in calls[16:-16]))
        self.assertEqual(len(calls), 32 + scales['matched']['trials'])

    def test_historical_phase2_fixed_retention(self):
        path = ROOT/'outputs/results/36b_stage36b_action_bank/phase2_eval/bank_eval_raw.json'
        if not path.exists():
            self.skipTest('Requires historical 36B reference records')
        records = []
        for row in json.loads(path.read_text())['bank_eval_rows']:
            bank = row['banks']['S']
            record = dict(rows=bank['candidates'], native=row['native'], common_sec=0.)
            methods = {k: p.replay(record, None, k) for k in ('fixed', 'full')}
            self.assertEqual(bank['selected_cand_idx'], methods['full']['winner'])
            records.append(dict(native=row['native'], methods=methods))
        fixed = p.summary(records)['fixed']
        self.assertEqual(fixed['n'], 16)
        self.assertAlmostEqual(fixed['retention'], .7213562536095272, places=10)
        self.assertGreater(fixed['vs_full']['ci95'][0], 0.)

    def test_conflicting_lock_stops(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'frozen.json'
            c.lock(path, {'input': 0})
            with self.assertRaises(RuntimeError):
                c.lock(path, {'input': 1})
            self.assertEqual(c.read(path), {'input': 0})

    def test_zero_or_negative_gain_has_no_retention(self):
        for native in (0.1, 0.2):
            records = [dict(native={p.RD: native}, methods={k: {p.RD: .2, 'seconds': 1.}
                       for k in ('full', 'fixed')})]
            self.assertIsNone(p.summary(records)['fixed']['retention'])


if __name__ == '__main__':
    unittest.main()
