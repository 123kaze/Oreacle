"""Verify the local reporting guard and wire-format audit without plotting any measurements."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location('plot38', Path(__file__).resolve().parents[1] / 'src/38_plot_rd.py')
plot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot)


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = dict(dataset='Kodak', name='kodim01.png', crop_xywh=[0, 0, 768, 512], save_png=False)

    def test_missing_records_stop_before_summary(self):
        lock = dict(rates=plot.RATES, images=[self.source], methods=list(plot.NAMES)[:6],
                    predictor=None, fixed=[0, 6, 15, 8])
        identity = hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()
        (self.folder / 'locked.json').write_text(json.dumps(lock))
        (self.folder / 'gates').mkdir()
        gates = dict(identity=identity, historical_images=24,
                     checks={k: {'native_check': {'unit_body_symbols_indexes_y_hat_rgb8_exact': True}}
                             for k in ('wide', 'tall', 'odd', 'largest')})
        (self.folder / 'gates/passed.json').write_text(json.dumps(gates))
        with self.assertRaisesRegex(ValueError, '285 locked records'):
            plot.audit(self.folder)

    def test_wire_headers_and_rate_arithmetic(self):
        body = struct.pack('>4I', 512, 768, 3, 0) + b'123z'
        rows = {}
        for name, header in [('Native', b''), ('M2', struct.pack('>h', -7)), ('Fixed4', struct.pack('<hB', -7, 6))]:
            data = header + body
            size = len(data)
            extra = len(header)
            pixels = 512 * 768
            row = dict.fromkeys(plot.FIELDS, 1.0)
            row.update(height=512, width=768, valid_pixels=pixels, y_bytes=3, z_bytes=1,
                       actual_bytes=size, byte_error=extra, bpp=8 * size / pixels, roundtrip_exact=True,
                       stream_sha256=hashlib.sha256(data).hexdigest(), overhead=extra, allocation_header_bytes=extra,
                       signaling_bpp=8 * extra / pixels, rd_stream_total=2 + 1.8 * 8 * size / pixels,
                       scale_q8=-7)
            if extra == 3:
                slots = [0, 6, 15, 8]
                row.update(cand_idx=6, independent_verified=True, slots=slots,
                           candidates=[dict(cand_idx=k, rd_stream_total=row['rd_stream_total'] + (k != 6),
                                            roundtrip_exact=True) for k in slots])
            rows[name] = row
            (self.folder / ('native.bin' if not extra else name + '.bin')).write_bytes(data)

        def check():
            record = dict(source=self.source, methods=rows, lock='id', rate=1.8)
            (self.folder / 'record.json').write_text(json.dumps(record))
            return plot.verify_record(self.folder, self.source, '1.8', list(rows), 'id')

        self.assertEqual(check(), rows)
        for name, field, value in [('M2', 'scale_q8', 7), ('Fixed4', 'cand_idx', 0),
                                   ('Fixed4', 'independent_verified', False), ('Native', 'bpp', 0.0)]:
            original = rows[name][field]
            rows[name][field] = value
            with self.subTest(name=name, field=field), self.assertRaises(ValueError):
                check()
            rows[name][field] = original
        (self.folder / 'native.bin').write_bytes(body[:-1] + b'Q')
        with self.assertRaises(ValueError):
            check()


if __name__ == '__main__':
    unittest.main()
