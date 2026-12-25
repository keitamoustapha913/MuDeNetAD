import unittest

import numpy as np
import torch

from normal_parts.exposure_check import standardize, views
from normal_parts.exposure_results import selected, stress
from normal_parts.landmark_contrast import Pairing


class ExposureTest(unittest.TestCase):
    def test_constant_copies_match_original_training(self):
        x = torch.randn(36, 2, 12)
        y = torch.randn(36, 5)
        a = Pairing.fit(x, y, 7, steps=6)
        b = Pairing.fit(
            x[:, None].expand(-1, 3, -1, -1), y[:, None].expand(-1, 3, -1), 7, steps=6
        )
        torch.testing.assert_close(a(x, y), b(x, y), rtol=0, atol=0)

    def test_held_images_cannot_change_training(self):
        x = torch.randn(18, 3, 5)
        for aug in [True, False]:
            a = standardize(x, 12, 1, aug)
            changed = x.clone()
            changed[12:] = 100
            torch.testing.assert_close(a[:12], standardize(changed, 12, 1, aug)[:12])

    def test_exposure_preserves_geometry_and_clips(self):
        im = np.full((50, 50, 3), 240, np.uint8)
        out = views(im, np.array([[20, 25]]), 8, 0.1)
        self.assertEqual([int(a[0, 0, 0, 0]) for a, b in out], [240, 216, 255])

    def test_flips_include_changed_slot_and_ignore_defects(self):
        rows = {
            "good/0": [[1], [0], [1]],
            "good/1": [[], [1], []],
            "logical_anomalies/0": [[1], [], []],
        }
        self.assertEqual(stress(rows, {0, 1}), [1, 2, 1, 2])
        self.assertEqual(stress(rows, {0}), [0, 1, 0, 1])

    def test_selection_checks_both_criteria(self):
        item = {"gain": [[0.5, 0.5], [0.5, 0.5], [-0.2, -0.2]], "counts": [0, 999, 0]}
        self.assertEqual(selected(item, 3, 2), {0})

    def test_shared_gain_is_a_separate_control(self):
        x = torch.randn(36, 3, 2, 12)
        y = torch.randn(36, 3, 5)
        shared = Pairing.fit(x, y, 7, steps=6, coupled=True)
        independent = Pairing.fit(x, y, 7, steps=6)
        self.assertFalse(
            torch.allclose(shared(x[:, 0], y[:, 0]), independent(x[:, 0], y[:, 0]))
        )
