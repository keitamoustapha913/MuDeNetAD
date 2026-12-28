import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_mass_geometry as geo


class GeometryTests(unittest.TestCase):
    def test_discovers_unequal_spacing_without_expected_count(self):
        field = np.zeros((80, 120), "f")
        for x, y in [(15, 10), (34, 58), (108, 23)]:
            field[y - 4 : y + 5, x - 3 : x + 4] = 1
        field[63:65, 10:12] = 1
        points = geo.candidates(field)
        np.testing.assert_array_equal(
            points[points[:, 0].argsort()], [[30, 20], [68, 116], [216, 46]]
        )
        self.assertEqual(len(geo.candidates(np.zeros_like(field))), 0)

    def test_one_patch_does_not_establish_a_population(self):
        data = np.zeros((8, 32, 32, 3), "B")
        with patch.object(geo, "weights", return_value=np.ones(512, "f")):
            self.assertIsNone(geo.Geometry.learn(data, 42))

    def test_alignment_rank_discriminates_boundary(self):
        frames = np.zeros((8, 80, 120, 3), "B")
        frames[:, :, 57:63] = 200
        high = geo.alignment(frames, np.float64([[30, 40], [89, 40]]))
        low = geo.alignment(frames, np.float64([[5, 40], [54, 40]]))
        self.assertGreater(high, 0.95)
        self.assertGreater(high, low)
        self.assertEqual(geo.alignment(frames * 0, np.float64([[5, 40], [54, 40]])), 0)

    def test_refine_reduces_misassigned_mass(self):
        images = np.zeros((16, 80, 120, 3), "B")
        for i, im in enumerate(images):
            im[:, 59:62] = 128
            for x in (20 + (i % 4) * 8, 76 + (i % 3) * 8):
                im[24:48, x : x + 12] = 255
        table = np.zeros(512, "f")
        table[-1] = 1.0
        start = np.float64([[22, 38], [58, 38]])
        state = torch.get_rng_state()
        centers = geo.refine(images, table, start, borders=True)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for sites, expected in ((start, False), (centers, True)):
            labels, _ = geo.partition(images.shape[1:3], sites)
            left = np.sum((images[..., 0] == 255) & (labels == 1), axis=(1, 2))
            self.assertEqual(bool(np.all(left == 24 * 12)), expected)
        self.assertLess(abs(centers[:, 0].mean() - 60), 5)
        self.assertTrue(np.isfinite(centers).all())

    def test_equal_channel_response_does_not_invent_sites(self):
        images = np.full((10, 32, 48, 3), 80, "B")
        self.assertIsNone(geo.Geometry.learn(images, 42))

    def test_no_shape_search_or_test_labels_for_learned_geometry(self):
        from normal_parts.site_visible_inventory import VisibleInventory

        train = np.zeros((8, 32, 48, 3), "B")
        centers = np.array([[12, 16], [36, 16]])
        with (
            patch(
                "normal_parts.site_visible_inventory.discover",
                side_effect=AssertionError,
            ),
            patch.object(geo.Geometry, "learn") as learn,
            patch.object(geo, "alignment", return_value=0.6),
        ):
            learn.return_value.refine.return_value = centers
            self.assertIsNone(VisibleInventory.learn_from_mass(train, train, 42))

    def test_validation_occupancy_veto(self):
        from normal_parts.site_visible_inventory import VisibleInventory

        train = np.zeros((8, 32, 48, 3), "B")
        masks = np.zeros((32, 48), bool)
        masks[1, 2] = True
        with (
            patch.object(geo.Geometry, "learn") as learn,
            patch.object(geo, "alignment", return_value=0.999),
            patch("normal_parts.site_visible_inventory.StableMass.learn") as mass,
            patch(
                "normal_parts.site_visible_inventory.Reference.learn",
                side_effect=AssertionError,
            ),
        ):
            learn.return_value.refine.return_value = np.array([[12, 16], [36, 16]])
            mass.return_value.predict.return_value = masks
            self.assertIsNone(VisibleInventory.learn_from_mass(train, train, 42))

    def test_outside_generators_recover_visible_cell_centers(self):
        initial = np.array([[7.0, 6.0], [7.0, 14.0]])
        fitted = np.array([[7.0, -30.0], [7.0, 49.0]])
        actual = geo.visible_centers((20, 16), fitted, initial)
        np.testing.assert_array_equal(actual, [[7.5, 4.5], [7.5, 14.5]])
        self.assertIs(geo.visible_centers((20, 16), initial, initial), initial)

    def test_empty_cell_reverts_to_evidence(self):
        initial = np.array([[7.0, 6.0], [7.0, 14.0]])
        fitted = np.array([[7.0, -30.0], [7.0, 6.0]])
        np.testing.assert_array_equal(
            geo.visible_centers((20, 16), fitted, initial), initial
        )

    def test_generated_two_rows_recover_missing_compartments(self):
        from normal_parts.site_mass_geometry_probe import probe

        result = probe((2, 3), 42)
        self.assertEqual(result["sites"], 6)
        self.assertEqual(result["healthy"], 0)
        self.assertEqual(result["hits"], 60)
        self.assertGreater(result["mean"], 90)
