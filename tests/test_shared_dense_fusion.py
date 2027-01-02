import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_dense_fusion import learn, practice, score


class FusionTests(unittest.TestCase):
    def test_simulation_matches_grid_and_preserves_input(self):
        image = np.full((317, 511, 3), 150, "B")
        edited, mask = practice(image, np.random.default_rng(42))
        self.assertEqual(edited[::4, ::4].shape[:2], mask.shape)
        self.assertGreater(mask.max(), 0.5)
        self.assertTrue((image == 150).all())
        self.assertTrue((edited != 150).any())
        again, duplicate = practice(image, np.random.default_rng(42))
        np.testing.assert_array_equal(again, edited)
        np.testing.assert_array_equal(duplicate, mask)

    def test_future_photos_do_not_change_fit_or_normalization(self):
        rng = np.random.default_rng(11)
        x = rng.random((10, 6, 9, 10), dtype="f")
        y = rng.random((6, 9, 10), dtype="f")
        state = torch.get_rng_state()
        prior = learn(x, y, 7, steps=4)
        torch.testing.assert_close(torch.get_rng_state(), state)
        x[7:] *= 1e5
        after = learn(x, y, 7, steps=4)
        np.testing.assert_array_equal(prior[:7], after[:7])
        self.assertTrue(np.isfinite(after).all())

    def test_training_split_and_healthy_threshold(self):
        x = np.zeros((16, 6, 6, 6), "f")
        x[12:14] = 2
        x[14, :, 3, 3] = 3
        x[15] = 2
        y = np.zeros((12, 6, 6), "f")
        y[10:, 3, 3] = 1
        truth = np.zeros((2, 6, 6), bool)
        truth[0, 3, 3] = True
        with patch(
            "normal_parts.shared_dense_fusion.learn",
            side_effect=lambda a, b, c: a[:, 0],
        ) as fit:
            rows = list(score(Path("test"), 42, x, y, 2, truth))
        self.assertEqual(
            [call.args[0].shape[1] for call in fit.call_args_list], [3, 3, 6]
        )
        self.assertTrue(all(len(call.args[1]) == 10 for call in fit.call_args_list))
        self.assertEqual(len(rows), 12)
        for row in rows[1::2]:
            self.assertIn(
                "real peaks 1 hits 1 alarms 0 mean 100.000 pooled 100.000", row
            )


class CommonTests(unittest.TestCase):
    def test_held_out_product_excluded_from_scaling_and_training(self):
        from normal_parts.shared_dense_common import train

        groups = {
            i: (np.full((2, 3, 4, 4), i), np.full((2, 4, 4), i)) for i in [1, 2, 3]
        }
        with patch("normal_parts.shared_dense_common.fit") as fit:
            train(groups, 42, exclude=2)
        x, y, _ = fit.call_args.args
        self.assertEqual(set(np.unique(x)), {1, 3})
        np.testing.assert_array_equal(x[:, 0], y)

    def test_random_crops_do_not_include_practice_evaluation(self):
        from normal_parts.shared_dense_common import crops

        y = np.broadcast_to(np.arange(96)[:, None, None], (96, 40, 47))
        x, y = crops(y[:, None], y, 7)
        self.assertEqual(x.shape, (320, 1, 32, 32))
        self.assertEqual(y.max(), 79)
        np.testing.assert_array_equal(x[:, 0], y)

    def test_limit_counts_each_photo_once(self):
        from normal_parts.shared_dense_limits import limits

        x = np.zeros((21, 4, 4), "f")
        x[:, 0, 0] = np.arange(21)
        np.testing.assert_array_equal(limits(x), [20, 19, 18])
