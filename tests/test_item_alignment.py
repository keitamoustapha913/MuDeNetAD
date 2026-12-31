import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import item_alignment as model
from normal_parts.item_alignment_results import compare, summary


class AlignmentTests(unittest.TestCase):
    def test_shifts_act_in_crop_frame_and_preserve_input(self):
        frames = np.array([[[[2.0, 0, 7], [0, 4.0, 9]]] * 10], dtype="f")
        original = frames.copy()
        with patch.object(
            model.film.items.dep, "views", side_effect=lambda images, moved: moved
        ):
            moved = model.shifted(None, frames, 42)
            np.testing.assert_array_equal(model.shifted(None, frames, 42), moved)
        np.testing.assert_array_equal(frames, original)
        np.testing.assert_array_equal(frames[..., :2], moved[..., :2])
        distance = (
            np.linalg.norm((moved[..., 2] - frames[..., 2]) / [2, 4], axis=-1) / 32
        )
        self.assertTrue(((distance >= 0.3) & (distance <= 1)).all())

    def test_learn_from_paired_crops_only(self):
        original = np.zeros((4, 96, 96, 3), "B")
        shifted = np.full_like(original, 255)
        before = torch.random.get_rng_state()
        net = model.fit(original, shifted, 42)
        self.assertTrue((model.scores(net, original) < 0).all())
        self.assertTrue((model.scores(net, shifted) > 0).all())
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        with self.assertRaises(ValueError):
            model.fit(original, shifted[:3], 42)

    def test_rejected_crop_restores_incoming_prediction(self):
        items = {"x": (10, [[4, 6]])}
        new = [10, 8, 9]
        old = {
            "limits": [[0.9, [2, 3], [1, 1], 0]],
            "test": {"x": [None, new, new, new, new]},
        }
        record = {"test": {"x": [new, new, None, new]}}
        self.assertEqual(compare(items, old, record)["x"][1], [[8, 9], [4, 6], [8, 9]])
        record["test"]["x"][2] = [10, 9, 9]
        with self.assertRaisesRegex(ValueError, "subset"):
            compare(items, old, record)
        record["test"]["x"][1] = None
        with self.assertRaisesRegex(ValueError, "evidence"):
            compare(items, old, record)

    def test_grouped_comparison_and_count_bounds(self):
        row = {
            "by_image": [[20, 30, 40], [50, 60, 70]],
            "dice": [35, 45, 55],
            "size": 6,
            "accepted": [[6] * 3] * 4,
            "available": 5,
            "detected": [3, 4, 5],
        }
        self.assertEqual(summary([row] * 3)["gain_interval"], [[10, 10], [20, 20]])
        row["detected"][-1] = 6
        with self.assertRaisesRegex(ValueError, "counts"):
            summary([row])

    def test_no_eligible_regions(self):
        with patch.object(model.film, "learn", return_value=[]):
            predict = model.inspector(None, 42)
            prev = np.ones((64, 64), bool)
            self.assertIs(predict(np.zeros((64, 64, 3), "B"), prev), prev)
