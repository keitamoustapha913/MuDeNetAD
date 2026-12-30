import itertools
import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_grid_resolution as fine


class FineTransferTest(unittest.TestCase):
    def test_ceiling_matches_exhaustive_search_with_unequal_cells(self):
        target = np.random.default_rng(16).random((7, 11)) < 0.25
        best = 0
        for flag in itertools.product((0, 1), repeat=9):
            mask = (
                cv.resize(
                    np.uint8(flag).reshape(3, 3),
                    (11, 7),
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )
            best = max(best, 2 * (mask & target).sum() / (mask.sum() + target.sum()))
        scores = fine.grid_limit([None, target], target.shape, 3)
        np.testing.assert_allclose(scores, [0, best])

    def test_known_colors_at_unusual_locations_are_locally_abnormal(self):
        train = np.zeros((4, 4, 4, 3), "B")
        train[:, 0] = 255
        query = np.roll(train[:1], 1, axis=1)
        features = fine.describe_fine(train, np.concatenate([train[:1], query]))
        self.assertEqual(features[0].count_nonzero(), 0)
        self.assertEqual(features[1, 6].count_nonzero(), 0)
        self.assertGreater(features[1, 0, 1, 1], 0)
        self.assertTrue(torch.isfinite(features).all())

    def test_crop_includes_synthetic_edit_even_on_border(self):
        y = torch.zeros((3, 128, 128))
        y[0, 0, 0] = 1
        y[1, -1, -1] = 1
        for step in (1, 4):
            x, t = fine.training_crops(y[:, None], y, step)
            self.assertEqual(x.shape, (3, 1, 32, 32))
            torch.testing.assert_close(x[:, 0], t)
            self.assertTrue(t[:2].sum((1, 2)).gt(0).all())
            self.assertEqual(t[2].sum(), 0)

    def test_pixel_counts_match_nearest_resize(self):
        fields = np.zeros((3, 8, 8), "f")
        fields[0, 1, 1] = 1
        fields[1, 2:4, 2:4] = 2
        fields[2, 3:5, 3:5] = 3
        target = np.ones((61, 72), bool)
        size, truth = fine.rc.areas([None, target], target.shape, 8)
        counts = fine.row_counts([fields], 1, size, truth)
        for i, mask in enumerate(fields[1:]):
            area = (
                cv.resize(mask, target.shape[::-1], interpolation=cv.INTER_NEAREST) > 0
            ).sum()
            np.testing.assert_array_equal(
                counts[i, 0], [area, target.size * i, area * i]
            )

    def test_refinement_stays_connected_to_coarse_warning(self):
        scores = np.full((2, 16, 16), -1, "f")
        scores[0, :4, :4] = 2
        scores[1, 4:8, 4:8] = 4
        scores[1, 8, 7] = 1
        scores[1, -1, -1] = 3
        mask, inside, grown, both = fine.refine(scores, 1)[0]
        self.assertEqual(mask.sum(), 16)
        self.assertEqual(inside.sum(), 16)
        self.assertEqual(grown.sum(), 17)
        self.assertEqual(both.sum(), 18)

    def test_conditional_fallback_keeps_the_existing_outline(self):
        a = np.zeros((3, 4, 4), "f")
        b = np.zeros((3, 16, 16), "f")
        a[1, 0, 0] = 1
        b[1:, -1, -1] = 1
        pred = fine.blend_masks(a, b, 1)
        np.testing.assert_array_equal(pred[0, 3], pred[0, 0])
        np.testing.assert_array_equal(pred[1, 3], pred[1, 1])
        self.assertEqual(pred[0, 2].sum(), 17)
