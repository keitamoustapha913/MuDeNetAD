import unittest

import numpy as np

from normal_parts.annulus import bands, decision, predict
from normal_parts.annulus_results import replay


class AnnulusTest(unittest.TestCase):
    def test_bands_match_direct_windows(self):
        rng = np.random.default_rng(42)
        im = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        sub = np.zeros((16, 16), bool)
        sub[8, 8] = True
        for nested in (True, False):
            x = bands(im, sub, nested)
            self.assertEqual(x.shape, (1, 30))
            y, z = np.indices(im.shape[:2])
            d = np.maximum(abs(y - 32), abs(z - 32))
            for i, (lo, hi) in enumerate(((-1, 4), (4, 12), (12, 24))):
                points = im[(d <= hi) & (d > (-1 if nested else lo))]
                np.testing.assert_allclose(
                    x[0, i * 10 : i * 10 + 3], points.mean(0), atol=0.0001
                )
                np.testing.assert_allclose(
                    x[0, i * 10 + 3 : i * 10 + 6], points.std(0), atol=0.001
                )

    def test_center_cannot_change_outer_color(self):
        im = np.zeros((64, 64, 3), np.uint8)
        sub = np.zeros((16, 16), bool)
        sub[8, 8] = True
        im[28:37, 28:37] = 255
        x = bands(im, sub)
        self.assertEqual(x[0, 0], 255)
        self.assertEqual(x[0, 10], 0)
        self.assertGreater(bands(im, sub, True)[0, 10], 0)

    def test_boundaries(self):
        im = np.full((17, 23, 3), 100, np.uint8)
        x = bands(im, np.ones((5, 6), bool))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((x[:, ::10] == 100).all())
        prior = np.ones(im.shape[:2], bool)
        self.assertIs(predict(None, None, None, im, prior), prior)

    def test_selection(self):
        self.assertFalse(decision([2, 2, 1], [1] * 3))
        self.assertFalse(decision([0.5, 0.4, 2], [1] * 3))
        self.assertTrue(decision([0.5, 1, 2], [1] * 3))
        r = {
            "a": {
                "cal": [[1, 1, 1]],
                "images": {"k": [10, [2, 1, 2], [[1, 2], [2, 3], [3, 4]]]},
            }
        }
        rows = {"a": {"k": [10, 0, 0]}}
        self.assertEqual(replay(rows, r)["a"]["k"], [10, 3, 4])
        self.assertEqual(rows["a"]["k"], [10, 0, 0])
        r["a"]["images"]["k"][-1] = []
        with self.assertRaises(ValueError):
            replay(rows, r)

    def test_spread_rejects_spike(self):
        from normal_parts.annulus import calibration, spread

        cut = calibration([[2, 1, 6], [1, 1, 4], [0, 0, 0]])
        self.assertEqual(cut, (2, 1, 6, 4))
        self.assertFalse(spread([9, 1, 10], cut))
        self.assertFalse(spread([1, 1, 8], cut))
        self.assertTrue(spread([1, 1, 10], cut))
        self.assertFalse(spread([0, 0, 0], cut))

    def test_five_products(self):
        from normal_parts.annulus_results import before, current
        from normal_parts.five_product_audit import audit

        for seed in ("42", "7"):
            rows = before(seed)
            new = current(seed)
            changed = [
                (v, new[n][k])
                for n, d in rows.items()
                for k, v in d.items()
                if new[n][k] != v
            ]
            self.assertEqual(len(changed), 1)
            for old, updated in changed:
                self.assertEqual(old[2], 0)
                self.assertGreater(updated[1], 0)
            self.assertTrue(all(v[-1] for _, _, v in audit(new)))
