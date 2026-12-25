import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.slot_density import align, footprints, jitter
from normal_parts.slot_density_results import METHODS, replace


class SlotTest(unittest.TestCase):
    def test_alignment_ignores_peak_order_and_incomplete_rows(self):
        inv = SimpleNamespace(centers=np.array([[0, 0], [10, 10]]), threshold=0)
        rows = np.array(
            [
                [[10, 11, 2], [0, 1, 1], [9, 9, -1]],
                [[0, 0, 2], [11, 10, -1], [9, 9, -3]],
            ]
        )
        np.testing.assert_array_equal(align(rows, inv), [[[0, 1], [10, 11]]])

    def test_sampled_points_are_inside_each_disk(self):
        p = np.array([[[100, 20], [30, 40]]])
        a = jitter(p, 7, np.random.default_rng(42), 500)
        self.assertLessEqual(np.linalg.norm(a - p, axis=-1).max(), 7)
        np.testing.assert_allclose(a.mean(0), p[0], atol=0.5)

    def test_learned_density_follows_variation(self):
        rng = np.random.default_rng(42)
        c = np.array([[32, 32], [96, 32]])
        p = c + rng.normal(size=(120, 2, 2)) * [[7, 1], [1, 7]]
        out = footprints(p[:90], p[90:], c, (64, 128), 4, 7)
        for i, mask in enumerate(out["learned"]):
            y, x = np.where(mask)
            self.assertGreater((x, y)[i].std(), (y, x)[i].std())
            self.assertLess(abs(mask.sum() - out["static"][i].sum()), 20)

    def test_only_spatial_masks_may_change(self):
        prior = {"good/0": [0, 0, 10], "logical_anomalies/0": [5, 2, 4]}
        s = {
            "brier": [[1.0, 1.0], [1.0, 1.0]],
            "images": {"good/0": prior["good/0"]},
            "fixed": True,
        }
        record = {
            "areas": {m: [12] for m in METHODS[1:]},
            "images": {
                "good/0": [
                    0,
                    [0],
                    0,
                    {m: [0, 10 if m == "original" else 12] for m in METHODS},
                ]
            },
        }
        rows = replace(record, prior, s, 1)
        self.assertEqual(rows["original"], prior)
        self.assertEqual(rows["learned"]["logical_anomalies/0"], [5, 2, 4])
        record["images"].clear()
        with self.assertRaises(ValueError):
            replace(record, prior, s, 1)
