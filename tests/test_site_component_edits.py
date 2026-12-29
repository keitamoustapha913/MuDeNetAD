import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_component_edits as edits


class ComponentEditsTest(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-13:14, -13:14]
        r = np.rint(np.hypot(x, y))
        self.samples = np.full((8, 27, 27, 3), 40, "B")
        self.samples[:, (r >= 8) & (r <= 11)] = [190, 170, 140]
        self.band = (6, 11)

    def test_geometry_tracks_normal_scale_and_declines_flat_regions(self):
        self.assertEqual(edits.geometry(self.samples), self.band)
        self.assertIsNone(edits.geometry(np.zeros_like(self.samples)))
        self.assertIsNone(edits.geometry(255 - self.samples))

    def test_reproducible_edits_keep_originals_and_separate_targets(self):
        before = self.samples.copy()
        result = edits.examples(self.samples, 42, self.band)
        np.testing.assert_array_equal(
            result, edits.examples(self.samples, 42, self.band)
        )
        np.testing.assert_array_equal(self.samples, before)
        masks = result[:, :, :, 3:]
        self.assertFalse(masks[::4].any())
        for j in range(3):
            self.assertTrue(masks[j + 1 :: 4, :, :, j].any())
        self.assertLessEqual(masks.sum(3).max(), 1)
        unchanged = ~masks.any(3)
        np.testing.assert_array_equal(result[:, :, :, :3][unchanged], before[unchanged])

    def test_training_is_repeatable_and_preserves_rng(self):
        state = torch.random.get_rng_state()

        def infer():
            return edits.predict(
                edits.fit(self.samples, 7, self.band, steps=2), self.samples
            )

        a = infer()
        self.assertEqual(a.shape, (8, 3, 27, 27))
        np.testing.assert_array_equal(a, infer())
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_gap_and_obstruction_change_different_measurements(self):
        y, x = np.mgrid[-26:27, -26:27]
        raw = np.full((3, 53, 53, 3), 40, "B")
        raw[:, (np.hypot(y, x) >= 15) & (np.hypot(y, x) < 22)] = 170
        raw[1, :, 36:] = 40
        raw[2, 25:29, 20:33] = 190
        good, gap, block = edits.evidence(raw, self.band)
        self.assertLess(gap[0], good[0])
        self.assertLess(gap[1], good[1])
        self.assertGreater(block[2], good[2])
        self.assertEqual(block[0], good[0])

    def test_projection_clips_at_border(self):
        mask = edits.project(
            np.ones((27, 27), "f"), np.array([0, 0, 0.8]), (192, 256), 10
        )
        self.assertEqual(mask.shape, (192, 256))
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[-1, -1])

    def test_flat_training_data_declines_before_fit(self):
        data = np.zeros((1, 192, 256, 3), "B")
        points = np.array([[[100, 90, 0.9], [200, 100, 0.4]]])
        with patch.object(edits, "fit") as fit:
            self.assertIsNone(
                edits.train_review((data, data, data), [points] * 3, 10, 7)
            )
            fit.assert_not_called()

    def test_strong_gap_uses_network_mask_but_extra_normal_item_preserves_count_warning(
        self,
    ):
        image = np.full((440, 640, 3), 40, "B")
        y, x = np.mgrid[:440, :640]
        radius = np.hypot(x - 201, y - 184)
        image[(radius >= 15) & (radius <= 22)] = [190, 170, 140]
        broken = image.copy()
        broken[:, 211:] = 40
        train = np.stack([image] * 4)
        test = np.stack([broken, broken])
        points = np.array([[80, 80, 0.9], [120, 120, 0.4]])
        positions = [np.stack([points] * 4), points[None], np.stack([points] * 2)]
        positions[2][1, 1, 2] = 0.8
        prediction = np.zeros((1, 3, 27, 27), "f")
        prediction[0, 0, 9:18, 19:25] = 1
        with (
            patch.object(edits, "fit", return_value=None),
            patch.object(edits, "predict", return_value=prediction) as predict,
        ):
            review = edits.train_review((train, image[None], test), positions, 10, 7)
            previous = np.zeros(image.shape[:2], bool)
            result = review(0, previous)
            self.assertTrue(result[184, 217])
            self.assertFalse(result[184, 201])
            self.assertIs(review(1, previous), previous)
            predict.assert_called_once()
