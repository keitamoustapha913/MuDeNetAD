import unittest

import numpy as np

from normal_parts.material_transition import (
    calibrate,
    discover_axis,
    fit,
    profile,
    propose,
)
from normal_parts.material_transition_results import compare


def layers(cuts):
    return np.stack(
        [
            np.broadcast_to(np.where(np.arange(64)[:, None] <= cut, 18, 6), (64, 56))
            for cut in cuts
        ]
    ).astype("B")


class TestMaterialTransition(unittest.TestCase):
    def test_learn_orientation_from_photos(self):
        cuts = np.arange(29, 35)
        images = layers(cuts)
        region = np.ones(images.shape[1:], bool)
        for k in range(4):
            turn, _, found = discover_axis(
                np.rot90(images, k, axes=(1, 2)), np.rot90(region, k)
            )
            self.assertEqual((turn + k) % 4, 0)
            np.testing.assert_array_equal(found, cuts)
        self.assertIsNone(discover_axis(layers([10, 52]), region))
        self.assertIsNone(discover_axis(np.ones_like(images), region))

    def test_model_follows_new_boundary(self):
        train = layers([30, 31, 32, 33])
        region = np.ones(train.shape[1:], bool)
        _, inside, cuts = discover_axis(train, region)
        model = fit(train, inside, cuts, 42)
        self.assertLessEqual(
            abs(int(profile(model, layers([16])[0], inside).argmax()) - 16), 1
        )

    def test_calibration_and_rotated_masks(self):
        limits = calibrate(np.arange(28, 36), [27, 37])
        region = np.ones((64, 56), bool)
        self.assertIsNone(propose(39, limits, region, 0, region.shape))
        for cut in (15, 45):
            score, (tight, wide) = propose(cut, limits, region, 1, (56, 64))
            self.assertEqual(score, max(27 - cut, cut - 37))
            self.assertTrue(tight.any())
            self.assertTrue((~tight | wide).all())
            self.assertLess(tight.sum(), wide.sum())
            self.assertEqual(tight.shape, (56, 64))

    def test_keep_existing_mask(self):
        r = {
            "range": [10, 20, 11, 19, 15],
            "limit": 2,
            "images": {"a": [4, 8, [[4, 5], [6, 9]]]},
        }
        data = {"turn": 1, "raw": r, "42": r, "7": r}
        self.assertEqual(compare({"a": (8, [(1, 1)])}, data, 7)["a"][1], [(1, 1)] * 5)
        self.assertEqual(compare({"a": (8, [(0, 0)])}, data, 7)["a"][1][-1], [4, 5])
        r["range"][0] = 14
        with self.assertRaises(ValueError):
            compare({}, data, 7)
