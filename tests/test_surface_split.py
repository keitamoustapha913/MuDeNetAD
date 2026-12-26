import unittest

import numpy as np

from normal_parts.surface_split import candidate, split
from normal_parts.surface_split_results import evaluate


class SplitTests(unittest.TestCase):
    def test_artificial_damage(self):
        im = np.full((64, 64, 3), 120, np.uint8)
        altered, target = split(im, np.random.default_rng(42))
        self.assertEqual(altered.shape, im.shape)
        self.assertTrue(((target >= 0) & (target <= 1)).all())
        self.assertGreater((target > 0).sum(), 0)
        self.assertGreater(np.abs(altered.astype(float) - im).sum(), 0)
        self.assertTrue((im == 120).all())

    def test_connected_mass(self):
        field = np.zeros((8, 8))
        field[0, 0] = 4
        field[2:4, 3:6] = 1
        mass, mask = candidate(field)
        self.assertEqual(mass, 6)
        self.assertEqual(mask.sum(), 6)
        self.assertFalse(candidate(-field)[1].any())

    def test_keep_existing_warning(self):
        old = {"a": [10, 0, 0], "b": [10, 5, 6]}
        record = {
            "limits": {"max": 1, "q97": 0.5},
            "images": {k: [10, {"max": [1, 2], "q97": [2, 4]}] for k in old},
        }
        for _, rows, hits in evaluate(old, record):
            self.assertEqual(hits, ["a"])
            self.assertEqual(rows["b"], old["b"])
        record["images"]["a"][1]["q97"] = [3, 3]
        with self.assertRaises(ValueError):
            list(evaluate(old, record))

    def test_require_confirmation_for_silent_and_existing(self):
        from normal_parts.split_inspector import expand

        masks = np.zeros((3, 16, 16), bool)
        masks[:2, 1:5, 1:5] = True
        masks[2, 3:5, 3:5] = True
        masks[1:, 10:12, 10:12] = True
        empty = np.zeros_like(masks[0])
        np.testing.assert_array_equal(expand(empty, masks), masks[0])
        self.assertFalse(expand(empty, masks, fallback=False).any())
        prior = empty.copy()
        prior[11, 11] = True
        self.assertEqual(expand(prior, masks).sum(), 4)
        masks[2] = False
        np.testing.assert_array_equal(expand(prior, masks), prior)

    def test_use_learned_material_route_only(self):
        from unittest.mock import Mock, patch

        from normal_parts.split_inspector import SplitInspector

        with (
            patch("normal_parts.branch_vote.BranchInspector.learn") as fit,
            patch("normal_parts.surface_split.SurfaceSplit.learn") as surface,
        ):
            fit.return_value = Mock(route="context")
            SplitInspector.learn(None, None, 42)
            surface.assert_not_called()
            fit.return_value = Mock(route="material")
            SplitInspector.learn(None, None, 7, surface_seeds=(31, 17, 23))
            self.assertEqual([x.args[-1] for x in surface.call_args_list], [31, 17, 23])

    def test_capacity_limits_pixel_additions(self):
        from normal_parts.split_inspector import capacity
        from normal_parts.split_progress import bounded

        prior = {"k": [10, 2, 4]}
        edits = {"k": [10, 4, 17]}
        self.assertEqual(bounded(prior, edits, capacity(2)), prior)
        self.assertEqual(bounded(prior, edits, capacity(3)), edits)
        with self.assertRaises(ValueError):
            bounded(prior, {"k": [10, 7, 5]}, 64)
