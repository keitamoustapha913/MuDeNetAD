import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_package_surfaces as surfaces


class PackageSurfaceTest(unittest.TestCase):
    def test_opening_requires_a_dominant_enclosure(self):
        image = np.zeros((180, 240), "B")
        image[50:100, 70:120] = 100
        self.assertEqual(surfaces.opening(image, 20), (0, None))

    def test_opening_excludes_exterior_and_shallow_folds(self):
        image = np.zeros((180, 240), "B")
        image[20:160, 20:220] = 100
        image[20:24, 50:100] = 0
        self.assertEqual(surfaces.opening(image, 20), (0, None))
        image[20:70, 120:136] = 0
        area, mask = surfaces.opening(image, 20)
        self.assertGreater(area, 500)
        self.assertTrue(mask[50, 130])
        self.assertFalse(mask[22, 75])
        self.assertFalse(mask[:20].any())

    def test_radial_outline_preserves_center(self):
        sample = np.zeros((128, 81))
        sample[:, 20:45] = 180
        mask = surfaces.annulus((160, 160), (19, 20, (80, 80), sample), 1)
        self.assertFalse(mask[80, 80])
        self.assertTrue(mask[80, 110])
        self.assertFalse(mask[80, 135])

    def test_only_unexplained_texture_contributes(self):
        image = np.zeros((120, 180), "B")
        image[20:100:2, 20:160] = 250
        prob = np.zeros((3, *image.shape), "f")
        prob[2, :, :90] = 1
        area, mask = surfaces.unexplained(image, prob, np.ones_like(image, bool))
        self.assertGreater(area, 1000)
        self.assertTrue(mask[50, 120])
        self.assertFalse(mask[50, 40])

    def test_learned_shaft_mask_controls_endpoint_sampling(self):
        image = np.zeros((160, 200), "B")
        prob = np.zeros((3, *image.shape), "f")
        prob[2, 70:90, 30:170] = 1
        prob[2, 20, 20] = 1
        [(weak, tips)] = surfaces.ends(image, prob, 25)
        np.testing.assert_allclose(sorted(t[0] for t in tips), [30, 169])
        image[65:95, 145:170] = 255
        [(strong, _)] = surfaces.ends(image, prob, 25)
        self.assertGreater(strong, weak)

    def test_no_calibration_support_disables_review(self):
        image = np.zeros((160, 200, 3), "B")
        with patch(
            "normal_parts.site_visible_parts.maps",
            return_value=[np.zeros((3, 80, 100), "f")],
        ):
            self.assertIsNone(
                surfaces.calibrate(
                    [image], [image], 25, np.ones((160, 200), bool), None
                )
            )

    def test_calibration_protects_specific_warning_from_opening(self):
        image = np.full((180, 240, 3), 10, "B")
        image[20:160, 20:220] = 100
        torn = image.copy()
        torn[20:70, 120:136] = 10
        prob = np.zeros((3, 90, 120), "f")
        region = np.ones(image.shape[:2], bool)
        with (
            patch("normal_parts.site_visible_parts.maps", return_value=[prob]),
            patch.object(surfaces, "holes", return_value=[(10,)]),
        ):
            review = surfaces.calibrate([image], [image], 25, region, None)
            empty = np.zeros_like(region)
            self.assertIs(review(image, empty, False, prob, None), empty)
            self.assertTrue(review(torn, empty, False, prob, None)[50, 130])
            specific = empty.copy()
            specific[100, 100] = True
            self.assertIs(review(torn, specific, False, prob, None), specific)
            self.assertFalse(
                review(image, region, True, prob, None, complete=True).any()
            )
            self.assertTrue(
                review(torn, region, True, prob, None, complete=True)[50, 130]
            )
            self.assertIs(
                review(image, specific, False, prob, None, complete=True), specific
            )

    def test_strong_residual_precedes_uncertain_endpoints(self):
        image = np.full((180, 240), 80, "B")
        region = np.ones_like(image, bool)
        residual = np.zeros_like(region)
        residual[40:80, 40:80] = True
        prob = np.zeros((3, *image.shape), "f")
        prob[2, 100:120, 60:180] = 1
        with patch.object(surfaces, "unexplained", return_value=(1600, residual)):
            result = surfaces.localize(
                image, prob, region, np.array([[128, 96]]), surfaces.rays(25), 0.1
            )
        np.testing.assert_array_equal(result, residual)
