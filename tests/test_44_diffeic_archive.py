"""Read-only Stage 44 file and summary checks; no CUDA or metric inference."""
import hashlib
import json
from pathlib import Path
from statistics import mean
import unittest

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / 'outputs/results/stage44-diffeic-pilot-20261220/pilot03'
COMPLETE = '5a98a024f377a31f825362d4b8eba8b530dcc284b937380fc0f7e0b9fc3c7285'
SCORES = '98e32c4a08cae6ac758dde097599e09ecf395d9316acb1bee62eed11b31675e0'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(PILOT.is_dir(), 'Local Stage 44 pilot archive not present')
class PilotArchiveTests(unittest.TestCase):
    def test_pilot_and_report(self):
        from PIL import Image

        def checked_json(path, expected):
            self.assertEqual(digest(path), expected, str(path))
            return json.loads(path.read_text(encoding='utf-8'))

        complete = checked_json(PILOT / 'complete.json', COMPLETE)
        lock = checked_json(PILOT / 'locked.json', complete['lock_sha256'])
        scores = checked_json(PILOT / 'postselect.json', SCORES)
        self.assertEqual(scores['pilot_complete_sha256'], COMPLETE)
        self.assertEqual(scores['pilot_lock_sha256'], complete['lock_sha256'])
        self.assertEqual(digest(ROOT / 'src/44_run_diffeic.py'), lock['runner_sha256'])
        for name, expected in lock['helpers'].items():
            self.assertEqual(digest(ROOT / 'src' / name), expected, name)

        native, uniform, entropy = lock['methods']
        rows = scores['rows']
        self.assertEqual(set(rows), set(complete['records']))
        self.assertEqual(len(rows), 8)
        errors = []
        for source in lock['images']:
            stem = Path(source['name']).stem
            folder = PILOT / stem
            record = checked_json(folder / 'record.json', complete['records'][stem])
            self.assertEqual(record['source'], source)
            self.assertEqual(record['lock_sha256'], complete['lock_sha256'])
            methods = record['methods']
            w, h = source['width'], source['height']
            for method in lock['methods']:
                with self.subTest(stem=stem, method=method):
                    row = methods[method]
                    stream = folder / f'{method}.bin'
                    self.assertEqual(digest(stream), row['stream_sha256'])
                    self.assertEqual(stream.stat().st_size, row['complete_bytes'])
                    self.assertEqual(row['header_bytes'], 0 if method == native else 14)
                    self.assertAlmostEqual(row['bpp'], 8 * stream.stat().st_size / (w*h), places=12)
                    with Image.open(folder / f'{method}.png') as image:
                        self.assertEqual((image.mode, image.size), ('RGB', (w, h)))
                        rgb = hashlib.sha256(f'{w}x{h}:'.encode('ascii') + image.tobytes())
                        self.assertEqual(rgb.hexdigest(), row['rgb_sha256'])
            self.assertEqual((folder / f'{uniform}.bin').read_bytes()[14:], (folder / f'{native}.bin').read_bytes())
            self.assertEqual(methods[uniform]['rgb_sha256'], methods[native]['rgb_sha256'])
            self.assertEqual(rows[stem]['metrics'][uniform], rows[stem]['metrics'][native])
            delta = methods[entropy]['complete_bytes'] - methods[uniform]['complete_bytes']
            self.assertEqual(delta, record['byte_error'])
            self.assertEqual(delta, rows[stem]['byte_error_entropy_minus_uniform'])
            self.assertEqual(abs(delta) <= 8, record['matched'])
            self.assertEqual(record['matched'], rows[stem]['byte_match'])
            errors.append(delta)
        self.assertEqual(errors, [0, 0, 0, -4, 16, -8, 8, 12])

        labels = ('lpips_alex', 'dists', 'pieapp', 'psnr_db', 'ms_ssim_rgb')
        matched = [r for r in rows.values() if r['byte_match']]
        for group, expected in [
            (list(rows.values()), [0.001600, -0.001177, -0.012949, -0.1699, -0.004954]),
            (matched, [0.001143, -0.001547, -0.040565, -0.1363, -0.005335]),
            ([r for r in matched if r['dataset'] == 'BSDS500'], [0.000720, -0.001687, -0.082087, -0.1092, -0.006089]),
            ([r for r in matched if r['dataset'] == 'CLICMobile'], [0.001988, -0.001266, 0.042478, -0.1905, -0.003828]),
        ]:
            for label, value in zip(labels, expected):
                delta = mean(r['metrics'][entropy][label] - r['metrics'][uniform][label] for r in group)
                self.assertEqual(round(delta, 4 if label == 'psnr_db' else 6), value, label)
