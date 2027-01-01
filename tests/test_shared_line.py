import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_line import Line, LineReview, select


class LineTests(unittest.TestCase):
    def test_existing_warning_preserved(self):
        mask = np.eye(4, dtype=bool)
        prior = SimpleNamespace(predict=lambda _: mask)
        self.assertIs(LineReview(prior, object()).predict(None), mask)
        self.assertIsNone(select(4, {"coreexpand": (2, 7)}))

    def test_rotated_projection_and_limits(self):
        image = np.zeros((30, 12, 3), "B")
        line = Line(SimpleNamespace(turn=1, thick=4, range=[3, 5]))
        z = np.zeros((20, 5, 3), "B")
        v = np.zeros((20, 5), "f")
        v[0, 2] = 3
        v[9:12, 2] = [1, 2, 1]
        line.net = SimpleNamespace(
            field=lambda _: (v, np.arange(20) // 5), limits=np.ones(4)
        )
        for width in (4, 8):
            line.sample = lambda _, w=width: (5, np.full(20, 6), z, w)
            opts = dict(line.options(image))
            self.assertEqual(opts["allraw"][1].sum(), 4)
            self.assertEqual("insideraw" in opts, width == 4)
            if width == 4:
                mask = opts["insideraw"][1]
                self.assertEqual(mask.shape, image.shape[:2])
                self.assertEqual(mask.sum(), 3)
                self.assertTrue(np.rot90(mask)[6, 14:17].all())

    def test_recovered_photos(self):
        from normal_parts.shared_line_report import apply, data, report

        for seed, hits, alarms in [(42, 64, 1), (7, 59, 0)]:
            b, p, rows = data(seed)
            d = apply(b, p, rows, select)
            self.assertEqual(len(d[p]), 312)
            self.assertEqual(report(d)["passed"], 12)
            for name, total in [("structural", hits), ("logical", 87)]:
                self.assertEqual(
                    sum(v[1] > 0 for k, v in d[p].items() if k.startswith(name)), total
                )
            self.assertEqual(
                sum(v[2] > 0 for k, v in d[p].items() if k.startswith("good")), alarms
            )
            for k, v in b[p].items():
                if v[2]:
                    self.assertEqual(d[p][k], v)
