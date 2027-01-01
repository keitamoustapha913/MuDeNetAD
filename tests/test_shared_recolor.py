import unittest

import numpy as np

from normal_parts.shared_recolor import RecolorReview, choose, match


class RecolorTests(unittest.TestCase):
    def test_partial_and_complete(self):
        opts = {"body": (0.9, 600), "compact": (60, 300), "thick": (0.5, 800)}
        self.assertEqual(choose(650, opts), "thick")
        self.assertIsNone(choose(1300, opts))
        self.assertIsNone(choose(0, opts))
        self.assertIsNone(choose(650, {}))

    def test_local_stain(self):
        opts = {"body": (0.25, 300), "compact": (60, 100), "core": (60, 120)}
        self.assertEqual(choose(310, opts), "core")
        opts["body"] = (0.6, 300)
        self.assertIsNone(choose(310, opts))

    def test_no_grid(self):
        class Prior:
            def predict(self, image):
                return image

        x = np.ones((5, 5), bool)
        self.assertIs(RecolorReview(Prior(), None).predict(x), x)

    def test_transfer_uses_observed_location(self):
        body = np.zeros((49, 49), bool)
        body[20:28, 20:28] = True
        tip = np.zeros_like(body)
        tip[23:25, 28:36] = True
        model = (body, tip, [(0, 0, 0, None, None, np.eye(2, 3))])
        crop = np.zeros((110, 110, 3), "B")
        crop[51:55, 70:86, 2] = 200
        rare = np.zeros(crop.shape[:2], bool)
        rare[45:61, 54:70] = True
        quality, signal, (_, projected) = match(crop, rare, model)
        self.assertGreater(quality, 0.9)
        self.assertGreater(signal, 0.7)
        self.assertGreater(projected[53, 78], 0.5)

    def test_error_sources(self):
        from normal_parts.shared_error_budget import breakdown, repeated

        rows = {
            "good/1": [0, 0, 20],
            "structural_anomalies/2": [16, 10, 20],
            "structural_anomalies/3": [5, 0, 0],
            "structural_anomalies/4": [7, 0, 20],
        }
        self.assertEqual(breakdown(rows), (12, 6, 30))
        area, counts = next(repeated(rows, minimum=3))
        self.assertEqual(area, 20)
        self.assertEqual(counts["structural_anomalies_excess"], 30)
        self.assertEqual(counts["good_excess"], 20)
