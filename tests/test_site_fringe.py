import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_fringe import Margin, connected, features, residual
from normal_parts.site_fringe_results import review


class FringeTests(unittest.TestCase):
    def test_distance_outside_channels(self):
        low = np.full((2, 2, 3), 40, "f")
        im = np.full_like(low, 50)
        im[0, 0, 1] = 10
        im[1, 0, 2] = 100
        x = residual((low, low + 20), im)
        np.testing.assert_array_equal(x, [[30, 0], [40, 0]])
        self.assertEqual(features(x, x, 2).shape, (2, 2, 7))

    def test_connected_requires_evidence(self):
        mask = np.eye(5, dtype=bool)
        mask[2, 2] = False
        peak = np.zeros((5, 5))
        peak[0, 0] = peak[0, 4] = 2
        hit = connected(mask, peak, 1)
        self.assertEqual(hit.sum(), 2)
        self.assertFalse(hit[4, 4])

    def test_interior_and_weak_changes(self):
        model = Margin(
            type("R", (), {"cutoff": 0.4})(),
            (0.0, 10.0),
            np.zeros((60, 60), "f"),
            10.0,
            np.zeros((1, 60, 60, 3), "B"),
        )
        im = np.zeros((60, 60, 3), "B")
        with patch(
            "normal_parts.site_fringe.crop",
            return_value=(1, im, np.eye(2, 3, dtype="f")),
        ):
            im[26:34, 26:34] = 255
            self.assertFalse(model.options(im, {}))
            im[6:14, 6:14] = 25
            self.assertEqual(set(model.options(im, {})), {"loose"})
            im[6:14, 6:14] = 55
            self.assertIn("fixed", model.options(im, {}))

    def test_review_uses_only_predicted_area(self):
        rows = {"a": [10, 5, 5], "b": [10, 0, 10]}
        fixed = {"a": [10, 1, 7], "b": [10, 8, 8]}
        record = {"fixed": fixed, "loose": fixed}
        self.assertEqual(
            review(rows, record, "fixed"), {"a": fixed["a"], "b": rows["b"]}
        )
        self.assertEqual(rows["a"][2], 5)
        with self.assertRaises(ValueError):
            review(rows, dict(record, loose={}), "fixed")

    def test_ring_changes_only_negative_samples(self):
        patches = np.full((3, 60, 60, 3), 100, "B")
        model = Margin(None, (90.0, 110.0), np.zeros((60, 60), "f"), 10.0, patches)
        a, b = model.examples(False)
        c, d = model.examples()
        np.testing.assert_array_equal(a, c)
        self.assertGreater(len(d), len(b))
        self.assertTrue(np.isfinite(d).all())
