import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_cell_damage as review


class CellDamageTests(unittest.TestCase):
    def test_scale_from_grid_to_photo_in_xy_order(self):
        points = review.centers(
            [(slice(2, 6), slice(3, 5)), (slice(6, 10), slice(0, 2))],
            (100, 160),
            (10, 8),
        )
        np.testing.assert_array_equal(points, [[80, 40], [20, 80]])

    def test_descriptor_separates_largest_piece_from_specks(self):
        x = np.zeros((10, 10), bool)
        np.testing.assert_array_equal(review.describe(x, 9), [0, 0, 0])
        x[2:5, 3:6] = True
        x[9, 9] = True
        np.testing.assert_allclose(review.describe(x, 18), [0.5, 0.9, 1.0])

    def test_simulation_deletes_and_cuts_the_same_component(self):
        im = np.zeros((2, 12, 16, 3), "B")
        im[:, 2:10, 4:12] = 255
        mass = SimpleNamespace(
            weights=np.arange(512),
            threshold=500,
            labels=np.ones(im.shape[1:3], int),
            typical=[64],
        )
        fragment = SimpleNamespace(template=np.ones((8, 8), bool), scale=1)
        rows = review.examples(mass, fragment, im, 7)
        np.testing.assert_array_equal(rows[0, 0], [0, 0, 0])
        self.assertTrue(0.1 < rows[0, 1, 0] < 0.8)
        np.testing.assert_array_equal(rows, review.examples(mass, fragment, im, 7))

    def test_fit_is_repeatable_and_keeps_rng(self):
        state = torch.get_rng_state()
        x = np.float32([[[0, 0, 0], [0.5, 1, 0.6]]])
        a, b = [review.fit(x, 7, steps=50)(torch.from_numpy(x)) for _ in range(2)]
        torch.testing.assert_close(a, b)
        self.assertTrue(a[0, 0, 0] < 0 < a[0, 1, 0])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIsNone(review.fit([], 7))

    def test_no_layout_passes_every_prior_through(self):
        prior = [(True, False, 0, 0, 0)]
        result = review.extend(None, {42: {"aligned": prior}}, {})
        self.assertEqual(set(result[42]), set(review.METHODS))
        self.assertTrue(all(v is prior for v in result[42].values()))

    def test_reject_inconsistent_cell_counts(self):
        with self.assertRaises(ValueError):
            review.evaluate(
                (),
                [np.zeros((4, 4, 3))],
                [np.ones((2, 2))],
                [(False, True, 0, 1, 0)],
                [np.eye(4, dtype=bool)],
            )

    def test_only_new_proposals_change_pixel_counts(self):
        prior = (False, True, 4, 2, 2)
        mask = np.eye(2, dtype=bool)
        with patch.object(
            review, "proposals", return_value={"blind": mask, "learned": None}
        ):
            output = review.evaluate(
                (), [np.zeros((2, 2, 3))], [np.ones((2, 2))], [prior], [mask]
            )
        self.assertEqual(output["blind"], [(False, True, 2, 2, 2)])
        self.assertEqual(output["learned"], [prior])
