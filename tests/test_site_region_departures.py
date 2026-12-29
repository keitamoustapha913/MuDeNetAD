import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_region_departures as review


class RegionalDepartureTest(unittest.TestCase):
    def test_features_use_cell_and_bound_distance(self):
        image = np.full((24, 32, 3), [20, 40, 100], "B")
        mask = np.zeros(image.shape[:2], bool)
        mask[10:12, 10:15] = True
        data = review.measurements(image, mask, np.full(mask.shape, 3, "f"))
        self.assertEqual(data.shape, (10, 16))
        np.testing.assert_array_equal(data[0, 1:4], [60, 20, 2])
        np.testing.assert_allclose(data[:, 4::4], 0, atol=1e-5)

    def test_dark_candidate_needs_local_texture_and_brightness_loss(self):
        mask = np.ones((32, 32), bool)
        data = np.zeros((mask.size, 16), "f")
        data[:, 3] = 1
        data[:, 13] = 120
        self.assertIsNone(review.dark(data, mask)[1])
        data[:, 13] = 40
        data[:, 12] = 12
        self.assertIsNone(review.dark(data, mask)[1])
        data[:64, 12] = 1
        self.assertEqual(review.dark(data, mask)[1].sum(), 64)

    def test_exterior_ignores_item_centers(self):
        mask = np.ones((24, 24), bool)
        data = np.zeros((mask.size, 16), "f")
        data[:, 0] = 200
        data[:, 4] = 3
        self.assertIsNone(review.exterior(data, mask)[1])
        data[:, 3] = 1.4
        self.assertTrue(review.exterior(data, mask)[1].all())

    def test_unrelated_or_small_warning_is_preserved(self):
        cell = np.zeros((32, 32), bool)
        cell[:, :16] = True
        children = np.stack([cell.copy(), cell.copy()])
        children[0, 16:] = False
        children[1, :16] = False
        images = np.zeros((3, 32, 32, 3), "B")
        priors = [~cell, cell.copy(), cell.copy()]
        priors[1][3:] = False

        class Group:
            def regions(self, im):
                return None, cell, None

        with (
            patch.object(review.inventory, "peaks", return_value=np.zeros((2, 3))),
            patch.object(review, "fit_material", return_value=lambda im, prior: cell),
        ):
            changes = review.review(
                (images, images, images),
                Group(),
                np.stack([cell]),
                children,
                42,
                priors,
            )
        self.assertEqual(list(changes), [2])

    def test_repeatable_training_restores_torch_state(self):
        data = np.random.default_rng(42).normal(size=(160, 16)).astype("f")
        state = torch.get_rng_state()
        first = review.learn([data], 7, True)[0]
        second = review.learn([data], 7, True)[0]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for a, b in zip(first.parameters(), second.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
