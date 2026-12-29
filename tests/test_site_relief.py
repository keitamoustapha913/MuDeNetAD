import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_inventory import Inventory
from normal_parts.site_relief import Relief, project, relief, responses


class ReliefTests(unittest.TestCase):
    def test_artificial_grooves_are_reproducible_and_have_both_flanks(self):
        image = np.full((48, 48, 3), 120, np.uint8)
        out, mask = relief(image, np.random.default_rng(42))
        again, _ = relief(image, np.random.default_rng(42))
        np.testing.assert_array_equal(out, again)
        self.assertTrue((image == 120).all())
        self.assertTrue((mask >= 0).all() and (mask <= 1).all())
        self.assertLess(out.min(), 120)
        self.assertGreater(out.max(), 120)

    def test_spatial_prior_changes_peak_but_keeps_connected_outline(self):
        raw = np.zeros((48, 48), "f")
        raw[:6, :6] = 1
        raw[22:26, 22:26] = 0.8
        weight = np.full_like(raw, 0.1)
        weight[20:28, 20:28] = 1
        uniform, weighted = responses(raw, weight)
        self.assertTrue(project(raw, uniform, 0.7)[0, 0])
        np.testing.assert_array_equal(project(raw, weighted, 0.7), raw == 0.8)
        self.assertFalse(project(raw, weighted, weighted.max()).any())
        self.assertFalse(project(raw * 0, weighted, 0.7).any())

    def test_inventory_runs_relief_after_color_and_preserves_existing_mask(self):
        image = np.zeros((48, 48, 3), "B")
        mask = np.eye(48, dtype=bool)
        with (
            patch.object(Inventory, "_discover", return_value=Inventory(object())),
            patch.object(
                Relief, "learn", return_value=Relief(None, None, None, None)
            ) as learned,
        ):
            model = Inventory.learn([image], [image], 42, relief=True)
            learned.assert_called_once()
        with (
            patch.object(Inventory, "_predict", return_value=np.zeros_like(mask)),
            patch.object(model, "chroma_field") as color,
        ):
            color.predict.return_value = mask
            self.assertIs(model.predict(image), mask)
