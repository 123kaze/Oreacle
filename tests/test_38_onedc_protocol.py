"""CPU-only Stage 38 tests. Run: python -m unittest discover -s tests"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image


MODULE = Path(__file__).resolve().parents[1] / 'src/38_onedc_protocol.py'
SPEC = importlib.util.spec_from_file_location('protocol38', MODULE)
protocol = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(protocol)


class FreezeTests(unittest.TestCase):
    @staticmethod
    def image(path, color, size=(4, 3)):
        image = Image.new('RGB', size, color)
        image.save(path)
        data = f'{size[0]}x{size[1]}:'.encode('ascii') + image.tobytes()
        return dict(name=path.name, path=str(path), width=size[0], height=size[1],
                    rgb_sha256=hashlib.sha256(data).hexdigest())

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.manifest = self.root / 'split.json'
        train = [dict(name=f'{i:04}.png', path=str(self.root / f'{i:04}.png'),
                      width=4, height=3, rgb_sha256=f'{i:064x}') for i in range(1, 801)]
        valid = [self.image(self.root / f'{i:04}.png', (i - 800, 1, 1)) for i in range(801, 901)]
        kodak = [self.image(self.root / f'kodim{i:02}.png', (i, 2, 2), (768, 512)) for i in range(1, 25)]
        # A Stage 16 digest is sufficient for unselected images. Training files
        # need not be mounted and their contents must not enter the test set.
        self.splits = dict(train=train, calibration=valid[::-1], test=kodak[::-1])
        self.save_manifest()
        self.clic = self.root / 'clic'
        valid_dir = self.clic / 'valid'
        valid_dir.mkdir(parents=True)
        for i in range(41):
            self.image(valid_dir / f'photo-{i:02}.png', (i, 3, 3))
        (self.clic / '__MACOSX').mkdir()
        (self.clic / '__MACOSX/._photo-00.png').write_bytes(b'not a PNG')

    def save_manifest(self):
        self.manifest.write_text(json.dumps(dict(protocol='DIV2K-HR-800-100/Kodak-24', splits=self.splits)))

    def test_frozen_sources(self):
        rows = protocol.freeze(self.manifest, self.clic)
        self.assertEqual(rows, protocol.freeze(self.manifest, self.clic / 'valid'))
        self.assertEqual(rows, json.loads(json.dumps(rows, allow_nan=False)))
        self.assertEqual([r['dataset'] for r in rows], ['Kodak'] * 24 + ['DIV2K'] * 30 + ['CLIC'] * 41)
        self.assertEqual(len({r['rgb_sha256'] for r in rows}), 95)
        self.assertEqual(rows[0], dict(dataset='Kodak', **self.splits['test'][-1]))
        ids = [int(Path(r['name']).stem) for r in rows[24:54]]
        self.assertEqual(ids, [851, 852, 853, 855, 856, 857, 858, 859, 860, 862, 863, 864, 865, 866, 868,
                               870, 871, 872, 874, 876, 878, 880, 881, 883, 887, 888, 889, 890, 892, 894])
        self.assertEqual([r['name'] for r in rows[54:]], [f'photo-{i:02}.png' for i in range(41)])

    def test_changed_image_fails_instead_of_sampling_a_replacement(self):
        self.image(self.root / '0851.png', (0, 0, 0))
        with self.assertRaisesRegex(ValueError, '0851.png'):
            protocol.freeze(self.manifest, self.clic)

    def test_clic_count_and_development_overlap(self):
        path = self.clic / 'valid/photo-40.png'
        path.unlink()
        with self.assertRaisesRegex(ValueError, '41'):
            protocol.freeze(self.manifest, self.clic)
        # Same pixels as excluded source 0831, with a different name.
        self.image(path, (31, 1, 1))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            protocol.freeze(self.manifest, self.clic)

    def test_malformed_split_or_training_overlap(self):
        self.splits['train'][0]['rgb_sha256'] = self.splits['calibration'][0]['rgb_sha256']
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            protocol.freeze(self.manifest, self.clic)
        self.splits['calibration'].pop()
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'calibration'):
            protocol.freeze(self.manifest, self.clic)


class GeometryTests(unittest.TestCase):
    def test_native_and_kodak_keep_all_pixels(self):
        kodak = dict(dataset='Kodak', width=512, height=768)
        clic = dict(dataset='CLIC', width=701, height=384)
        self.assertEqual(protocol.crop_rectangle(kodak, 'center384'), [0, 0, 512, 768])
        self.assertEqual(protocol.crop_rectangle(clic, 'native'), [0, 0, 701, 384])

    def test_fallback_centers_one_fixed_crop_without_resizing(self):
        clic = dict(dataset='CLIC', width=701, height=384)
        div2k = dict(dataset='DIV2K', width=2040, height=1572)
        self.assertEqual(protocol.crop_rectangle(clic, 'center384'), [158, 0, 384, 384])
        self.assertEqual(protocol.crop_rectangle(div2k, 'center384'), [828, 594, 384, 384])
        with self.assertRaises(ValueError):
            protocol.crop_rectangle(dict(clic, height=383), 'center384')
        with self.assertRaises(ValueError):
            protocol.crop_rectangle(clic, 'unsupported')


class BdRateTests(unittest.TestCase):
    ref = [(0.1, 0.4), (0.2, 0.3), (0.5, 0.1)]

    def test_input_order_and_sign(self):
        for factor in (1.0, 0.9, 1.25):
            alt = [(factor * r, d) for r, d in reversed(self.ref)]
            result = protocol.bd_rate(self.ref, alt)
            self.assertTrue(result['valid'])
            self.assertEqual(result['common_support'], [0.1, 0.4])
            for field in ('pchip_pct', 'log_linear_pct'):
                self.assertAlmostEqual(result[field], 100 * (factor - 1))
            self.assertAlmostEqual(result['abs_gap_pp'], 0.0)

    def test_nonuniform_knots_and_clipped_cubic(self):
        # In log rate, ref secants are -2, -1/2 and the three limited
        # derivatives are -5/2, -6/7, 0. Exact means on [3/2,3] are
        # 7493/4032 (cubic) and 2 (linear); test y=5-x averages 11/4.
        ref = [(math.exp(y), x) for x, y in [(1, 4), (2, 2), (4, 1)]]
        alt = [(math.exp(5 - x), x) for x in (1.5, 2, 3)]
        result = protocol.bd_rate(ref, alt)
        self.assertEqual(result['common_support'], [1.5, 3.0])
        self.assertAlmostEqual(result['pchip_pct'], 100 * math.expm1(3595 / 4032))
        self.assertAlmostEqual(result['log_linear_pct'], 100 * math.expm1(3 / 4))
        self.assertAlmostEqual(result['abs_gap_pp'], result['pchip_pct'] - result['log_linear_pct'])

    def test_overlap_inside_one_reference_segment(self):
        ref = [(math.exp(-x), x) for x in (0, 1, 4)]
        alt = [(0.75 * math.exp(-x), x) for x in (1.5, 1.75, 2)]
        result = protocol.bd_rate(ref, alt)
        self.assertEqual(result['common_support'], [1.5, 2.0])
        self.assertAlmostEqual(result['pchip_pct'], -25)
        self.assertAlmostEqual(result['log_linear_pct'], -25)

    def test_invalid_curves_report_null_not_nan(self):
        for alt in (self.ref[:2], self.ref + [(1.0, 0.0)],
                    [(0.1, 0.6), (0.2, 0.5), (0.3, 0.4)],  # just touches
                    [(0.1, 0.7), (0.2, 0.6), (0.3, 0.5)],  # disjoint
                    *([first, *self.ref[1:]] for first in [(math.inf, 0.4), (0.1, math.nan),
                                                         (0.0, 0.4), (-1, 0.4), (0.1, 0.3),
                                                         (0.2, 0.4), (0.4, 0.4)])):
            with self.subTest(curve=alt):
                result = protocol.bd_rate(self.ref, alt)
                self.assertFalse(result['valid'])
                self.assertTrue(result['reason'])
                for key in ('pchip_pct', 'log_linear_pct', 'abs_gap_pp'):
                    self.assertIsNone(result[key])
                json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
