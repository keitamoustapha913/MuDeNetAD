import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.background_intrusion import Intrusion
from normal_parts.background_intrusion_results import compare


class BackgroundTest(unittest.TestCase):
    def test_radius_ignores_long_thin_strip(self):
        image = np.zeros((80, 80, 3), np.uint8)
        logits = torch.full((40, 40, 1), -10.0)
        logits[1, 2:37] = 10
        logits[20:25, 20:25] = 10
        model = Intrusion(
            Mock(return_value=logits),
            0,
            1,
            np.ones((40, 40), bool),
            {"train": [1] * 3, "val": [1] * 3},
        )
        self.assertEqual(next(model.components(image))[0], 35)
        model.compact = True
        value, mask = next(model.components(image))
        self.assertAlmostEqual(value, 3.0)
        self.assertEqual(mask.sum(), 25)
        self.assertEqual(model.masks(image)["1_1"].sum(), 100)
        model.limits["val"] = [3] * 3
        self.assertEqual(model.masks(image), {})

    def test_require_gap_and_preserve_color(self):
        prior = {"k": [10, 0, 9]}
        stage = {
            "images": {"k": [10, {"1_9": [7, 7]}]},
            "limits": {"train": [1] * 3, "val": [2] * 3},
        }
        blank = {"images": {"k": [10, {}]}}
        gap = {"images": {"k": [10, {"stat_grow9": [6, 6]}]}}
        color = {"images": {"k": [10, {"peak": [3, 4]}]}}
        self.assertEqual(compare(prior, stage, blank, blank)["1_9_restore"], prior)
        self.assertEqual(compare(prior, stage, gap, color)["1_9_restore"], prior)
        self.assertEqual(
            compare(prior, stage, gap, blank)["1_9_restore"]["k"], [10, 7, 7]
        )
