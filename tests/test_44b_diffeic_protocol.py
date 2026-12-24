import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('stage44b_protocol', ROOT / 'src/44b_diffeic_protocol.py')
protocol = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(protocol)


class Stage44bSourceTests(unittest.TestCase):
    def setUp(self):
        # Exercise selection even on a clean checkout without the experiment archive.
        self.manifest = dict(protocol=protocol.STAGE42_PROTOCOL, images=[
            dict(dataset=dataset, name=f'{dataset}_{i:02d}.png', seed=42000 + offset + i,
                 width=481, height=321, crop_xywh=[0, 0, 481, 321], rgb_sha256=f'{offset+i:064x}')
            for dataset, offset in [('BSDS500', 0), ('CLICMobile', 30)] for i in range(30)
        ])

    def test_selection_is_fixed_15_plus_15_and_disjoint_from_stage44(self):
        rows = protocol.select_new_sources(self.manifest)
        self.assertEqual(len(rows), 30)
        self.assertEqual([row['name'] for row in rows[:15]], [f'BSDS500_{i:02d}.png' for i in range(4, 19)])
        self.assertEqual([row['name'] for row in rows[15:]], [f'CLICMobile_{i:02d}.png' for i in range(4, 19)])
        self.assertFalse(any(row['name'] in protocol.PILOT_NAMES for row in rows))
        self.assertEqual(len({row['rgb_sha256'] for row in rows}), 30)

    def test_selection_rejects_wrong_protocol_or_missing_source(self):
        wrong = dict(self.manifest, protocol='wrong')
        with self.assertRaises(ValueError):
            protocol.select_new_sources(wrong)
        missing = dict(self.manifest, images=self.manifest['images'][:-1])
        with self.assertRaises(ValueError):
            protocol.select_new_sources(missing)

    def test_rejects_duplicate_identity_changed_seed_or_crop(self):
        rows = self.manifest['images']
        for update in (dict(rgb_sha256=rows[5]['rgb_sha256']), dict(seed=1), dict(crop_xywh=[0, 0, 64, 64])):
            with self.subTest(update=update), self.assertRaises(ValueError):
                protocol.select_new_sources(dict(self.manifest, images=rows[:4] + [dict(rows[4], **update)] + rows[5:]))

    def test_selection_record_matches_frozen_archive(self):
        path = ROOT / 'outputs/results/stage42-budget-v1-20261219-kkJq9Z/inputs/sources.json'
        if not path.is_file():
            self.skipTest('Local Stage 42 manifest not present')
        manifest = json.loads(path.read_text(encoding='utf-8'))
        selected = protocol.select_new_sources(manifest)
        pilot = {r['rgb_sha256'] for r in manifest['images'] if r['name'] in protocol.PILOT_NAMES}
        self.assertTrue(pilot.isdisjoint(r['rgb_sha256'] for r in selected))
        record = protocol.selection_record(path, selected)
        self.assertEqual(record['stage42_manifest_sha256'], protocol.STAGE42_MANIFEST_SHA256)
        payload = json.dumps(record, sort_keys=True, ensure_ascii=False, indent=2) + '\n'
        self.assertEqual(hashlib.sha256(payload.encode()).hexdigest(), protocol.STAGE44B_SELECTION_SHA256)


if __name__ == '__main__':
    unittest.main()
