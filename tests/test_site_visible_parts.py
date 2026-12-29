import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_profile_completion as profiles
from normal_parts import site_visible_parts as parts


class VisiblePartsTest(unittest.TestCase):
    def test_selected_training_rows_stay_aligned(self):
        images = np.arange(20)
        with (
            patch.object(
                profiles.dense,
                "teachers",
                side_effect=lambda im, _: None if im % 3 == 0 else im + 1,
            ),
            patch.object(profiles.dense, "train", return_value="model"),
        ):
            prior = profiles.fit(images, [10, 20], 42)
            model, pairs, selected, indices = profiles.fit(
                images, [10, 20], 42, with_indices=True
            )
        self.assertEqual(model, prior[0])
        np.testing.assert_array_equal(pairs, prior[1])
        np.testing.assert_array_equal(selected, images[list(indices)])
        np.testing.assert_array_equal(pairs, np.asarray(selected) + 1)

    def test_targets_resize_shaft_and_preserve_compact_identity(self):
        image = np.zeros((384, 512, 3), "B")
        y = parts.target_map(
            image,
            np.array([[[40, 60], [200, 60]]]),
            np.array([[20, 30], [160, 90]]),
            np.array([[0], [1]]),
            8,
        )
        self.assertEqual(y[30, 50], 3)
        self.assertEqual(y[30, 20], 1)
        self.assertEqual(y[90, 160], 2)
        self.assertEqual(y[0, 0], 0)

    def test_network_training_does_not_change_random_state(self):
        x = torch.zeros(2, 3, 32, 32)
        y = torch.zeros(2, 32, 32, dtype=torch.long)
        state = torch.get_rng_state()
        net = parts.fit(x, y, 7, steps=2)
        self.assertEqual(net(x).shape, (2, 4, 16, 16))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_gap_requires_agreement_and_wraps_at_zero(self):
        centers = np.array([[45, 45], [100, 90]])
        raw = np.full((2, 72, 27), 170, "B")
        self.assertIsNone(parts.gap((192, 256), centers, raw, 10))
        raw[1, -6:] = 20
        raw[1, :6] = 20
        missing = parts.gap((192, 256), centers, raw, 10)
        self.assertTrue(missing[90, 108])
        self.assertFalse(missing[90, 92])
        self.assertIsNone(parts.gap((192, 256), centers, raw[::-1], 10))

    def test_missing_component_extent_excludes_other_parts(self):
        image = np.full((192, 256, 3), 10, "B")
        image[20:150, 20:200] = 90
        region = np.zeros(image.shape[:2], bool)
        region[24:140, 30:180] = True
        prob = np.zeros((3, 192, 256), "f")
        prob[1, 50:70, 50:70] = 1
        mask = parts.available(image, region, prob, 10)
        self.assertTrue(mask[21, 21])
        self.assertFalse(mask[55, 55])
        self.assertFalse(mask[35, 195])
        self.assertFalse(mask[15, 150])

    def test_elongated_shortfall_keeps_missing_alarm(self):
        image = np.zeros((60, 80, 3), "B")
        region = np.ones(image.shape[:2], bool)
        record = (None, None, np.ones((4, 72)))
        self.assertIsNone(
            parts.replacement(
                image, record, None, 0.5, 2, True, region, region, 10, (0.3, 1, 100)
            )
        )
