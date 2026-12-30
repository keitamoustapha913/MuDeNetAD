import unittest

import numpy as np

from normal_parts.material_residual import center, components, signal, simulate
from normal_parts.material_residual_results import extend


class MaterialResidual(unittest.TestCase):
    def test_align_and_restore(self):
        im = np.zeros((80, 48, 3), np.uint8)
        im[20:60, 19:39] = 110
        aligned, offset = center(im, 20, 60)
        self.assertEqual(offset, 5)
        np.testing.assert_array_equal(np.roll(aligned, offset, axis=1), im)

    def test_keep_only_connected_changes_with_strong_evidence(self):
        z = np.zeros((20, 30))
        z[2:10, 2:9] = 1.7
        z[6, 4] = 5
        z[13:19, 20:27] = 3
        z[2, 25] = 8
        self.assertEqual(components(z, 1.4, 4).sum(), 56)
        self.assertEqual(signal(np.zeros((20, 30, 3)), z, np.zeros(3)).shape, (12,))

    def test_reproducible_synthetic_changes(self):
        x = np.zeros((16, 60, 48, 3), dtype="f")
        x[:, 38:] = 0.8
        ids = np.zeros(len(x), int)
        args = (x, ids, x[:1], np.zeros_like(x[:1]), 38, 25, 42)
        a, y, _, _ = simulate(*args)
        self.assertEqual(set(y), {0, 1})
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(a, simulate(*args)[0])

    def test_compare_classifier_and_unfiltered_masks(self):
        record = {
            "counts": [10, 10],
            "turns": 0,
            "threshold": 4,
            "score": 0.9,
            "images": {"a": [True, 0.2, 100, 10, 7, 9]},
        }

        def decisions(area):
            return extend({"a": (10, [[0, area]])}, record)["a"][1]

        self.assertEqual(decisions(5)[-2:], [[0, 5], [7, 9]])
        self.assertEqual(decisions(100)[-1], [0, 100])
        record["images"]["a"][0] = False
        with self.assertRaises(ValueError):
            decisions(0)
