import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.bridge_surface import bright, choose, split_span, terminal
from normal_parts.bridge_surface_results import compare


class BridgeSurfaceTest(unittest.TestCase):
    def setUp(self):
        self.b = SimpleNamespace(
            gap=90, width=10, pitch=30, depth=60, cut=100, heights=np.array([60])
        )
        self.im = np.zeros((100, 260, 3), np.uint8)
        self.boxes = [(40, 20, 20, 60), (200, 20, 20, 60)]

    def test_white_link(self):
        self.im[45:55, 60:200] = 220
        self.assertEqual(bright(self.im, self.b).sum(), 1400)
        self.im[45:55, 60:200, 0] = 0
        self.assertIsNone(bright(self.im, self.b))

    def test_internal_break(self):
        self.im[45:55, 60:200, 2] = 220
        self.assertIsNone(split_span(self.im, self.boxes, self.b))
        self.im[:, 115:135] = 0
        mask = split_span(self.im, self.boxes, self.b)
        self.assertTrue(mask[50, 125])
        self.assertFalse(mask[50, 80])
        self.im[65:75, 60:200, 2] = 220
        self.assertIsNone(split_span(self.im, self.boxes, self.b))

    def test_two_complete_parallel_links(self):
        self.im[45:55, 60:200, 2] = 220
        self.im[65:75, 60:200, 2] = 220
        self.assertIsNone(split_span(self.im, self.boxes, self.b))

    def test_extra_body(self):
        rects = [((x, 50), (60, 60), 0) for x in (40, 130, 220)]
        m = terminal(self.im, self.b, rects, np.ones(3))["extra"]
        self.assertTrue(m[50, 130])
        self.assertFalse(m[50, 40])

    def test_confidence(self):
        self.assertIsNone(choose({"strip": 1, "wide": 1}, -0.1, 0))
        self.assertEqual(choose({"split": 1, "strip": 1, "wide": 1}, 0.1, 100), "split")

    def test_prior_coverage(self):
        rows = {"demo": {"photo": [80, 10, 20]}}
        data = {
            "demo": {
                "area": 200,
                "images": {"photo": [80, 1, {"strip": [25, 30], "wide": [50, 90]}]},
            }
        }
        with self.assertRaises(ValueError):
            compare(rows, data, {"demo": None}, "full")
        self.assertEqual(
            compare(rows, data, {"demo": {}}, "full")["demo"]["photo"], [80, 50, 90]
        )

    def test_require_confirmation_before_clearing_broad_mask(self):
        for fraction in (0, 0.2, 0.25, 1):
            self.assertIsNone(choose({"confirmed": 1}, 0, fraction))
        self.assertIsNone(choose({}, 0, 0.35))
        self.assertEqual(choose({"confirmed": 1}, 0, 0.35), "confirmed")
        self.assertIsNone(choose({"confirmed": 1}, 0, 0.35, "local"))

    def test_loose_piece_needs_two_ends_and_sufficient_width(self):
        from normal_parts.bridge_surface import loose

        rects = [((x, 50), (60, 60), 0) for x in (40, 220)]
        scores = np.zeros(self.im.shape[:2], "f")
        scores[45:55, 60:200] = 1
        self.assertIsNone(loose(scores, rects, self.b))
        scores[10:32, 110:140] = 1
        self.assertIsNone(loose(scores, rects[:1], self.b))
        result = loose(scores, rects, self.b)
        self.assertTrue(result[20, 120])
        self.assertFalse(result[50, 120])
