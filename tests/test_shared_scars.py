import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_scars as scars


class ScarsTests(unittest.TestCase):
    def setUp(self):
        self.tile = np.full((80, 80, 3), 120, "B")
        self.tiles = [(0, 0, 80, self.tile)]

    def test_synthetic_target_is_repeatable_and_local(self):
        a, m = scars.edits(self.tile, np.random.default_rng(42))
        b, n = scars.edits(self.tile, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(m, n)
        self.assertTrue(m.any())
        self.assertLess(m.mean(), 0.3)
        self.assertGreater(np.abs(a.astype(float) - 120)[m > 0].mean(), 5)
        self.assertTrue((self.tile == 120).all())

    def test_model_training_repeats_and_preserves_rng(self):
        rng = torch.random.get_rng_state()
        a = scars.scartrain([self.tile], 7, steps=2)
        b = scars.scartrain([self.tile], 7, steps=2)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        np.testing.assert_array_equal(
            scars.scarfields(a, self.tiles), scars.scarfields(b, self.tiles)
        )

    def test_restore_rotated_scores_and_discount_rim(self):
        image = np.zeros((40, 40), "f")
        image[14, 18] = image[4, 20] = 1
        with patch.object(
            scars, "scarfields", side_effect=[[np.rot90(image, k)] for k in range(4)]
        ):
            row = next(scars.responses(None, self.tiles))
        np.testing.assert_array_equal(row["rotated"], image)
        self.assertLess(row["complete"][4, 20], 1)
        self.assertEqual(row["complete"][14, 18], 1)

    def test_project_keeps_only_connected_pixels(self):
        field = np.zeros((40, 40), "f")
        field[:5, :5] = 0.6
        field[20:30, 20:30] = 0.6
        field[21, 21] = 1
        mask = scars.project(field, 0.9, 40)
        self.assertEqual(mask.sum(), 100)
        self.assertFalse(mask[0, 0])
        self.assertIsNone(scars.project(field, 1, 40))

    def test_missing_inventory_disables_training(self):
        self.assertIsNone(scars.Scars.learn([], [self.tile], [self.tile], 42))

    def test_existing_warnings_are_preserved(self):
        model = scars.Scars([None], None, {"complete": 1}, 1)
        prior = np.eye(80, dtype=bool)
        self.assertIs(model.options(self.tile, prior)["complete"], prior)

    def test_skip_truncated_crops(self):
        part = SimpleNamespace(region=np.ones((128, 160), bool), radius=10)
        with patch.object(scars.spo, "peaks", return_value=[(10, 0, 0), (10, 60, 80)]):
            self.assertEqual(len(scars.cuts(self.tile, part)), 1)
