import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import site_region_inventory as inv


class RegionInventoryTests(unittest.TestCase):
    def setUp(self):
        self.region = np.zeros((18, 30), bool)
        self.region[3:15, 5:20] = True
        self.prior = np.zeros_like(self.region)
        self.prior[0, 0] = True
        self.masks = {"material": self.prior, "material_whole": self.prior}
        crowd = Mock(part=self.region, limit=0, radius=2)
        mix = SimpleNamespace(
            crowd=crowd,
            layouts=np.ones((24, 2, 2)),
            net=None,
            expected=1,
            center=0,
            scale=1,
            healthy=0.1,
        )
        self.model = inv.RegionInventory(None, mix)
        self.points = np.array([[8, 8, 1], [12, 8, 1], [18, 8, -1]])

    def test_cut_thin_spur_and_keep_small_components(self):
        extended = self.region.copy()
        extended[8, 20:29] = True
        tiny = np.eye(4, dtype=bool)
        (opened, code), (unchanged, _) = inv.clean_parts([(extended, 7), (tiny, 2)])
        self.assertEqual(code, 7)
        self.assertFalse(opened[8, 28])
        self.assertTrue(opened[8, 10])
        self.assertTrue(extended[8, 28])
        np.testing.assert_array_equal(unchanged, tiny)

    def test_shortage_requires_material_confirmation(self):
        self.points[1, 2] = -1
        gap = np.zeros_like(self.region)
        gap[8:12, 12:15] = True
        with patch.object(inv, "vacancy", return_value=gap) as estimate:
            result = self.model.review(None, self.masks, self.points)
            estimate.assert_not_called()
            np.testing.assert_array_equal(result["region_mix"], self.prior)
            self.masks["material_whole"] = self.region
            self.masks["material"] = self.prior | self.region
            result = self.model.review(None, self.masks, self.points)
            np.testing.assert_array_equal(result["region_mix"], gap | self.prior)
            np.testing.assert_array_equal(estimate.call_args.args[1], [[8, 8]])

    def test_verified_surplus_preserves_other_regions(self):
        self.points[-1, 2] = 1
        crowd = self.model.mix.crowd
        crowd.options.return_value = {"count": self.region}
        initial = self.model.review(None, self.masks, self.points)
        np.testing.assert_array_equal(initial["region_count"], self.prior)
        crowd.options.return_value["verified"] = self.region
        result = self.model.review(None, self.masks, self.points)
        np.testing.assert_array_equal(result["region_count"], self.region | self.prior)

    def test_wrong_mix_with_correct_count_requires_inside_positions(self):
        with (
            patch.object(inv, "interiorvec", return_value=np.zeros((2, 3))),
            patch.object(inv, "deviation", return_value=1),
        ):
            result = self.model.review(None, self.masks, self.points)
            np.testing.assert_array_equal(result["region_count"], self.prior)
            np.testing.assert_array_equal(
                result["region_mix"], self.region | self.prior
            )
            self.points[0, 0] = 28
            result = self.model.review(None, self.masks, self.points)
            np.testing.assert_array_equal(result["region_mix"], self.prior)


class PatternTests(unittest.TestCase):
    def test_require_mean_and_peak_and_ignore_never_observed_values(self):
        from normal_parts.site_region_patterns import score

        low = np.ones((4, 2), "f")
        low[:, 1] = 0
        observed = low.copy()
        observed[0, 0] = 0.1
        self.assertEqual(score(low, observed), 1)
        observed[3, 0] = 0.25
        self.assertEqual(score(low, observed), 4)

    def test_existing_prediction_is_preserved(self):
        from normal_parts.site_region_patterns import Patterns

        prior = np.eye(4, dtype=bool)
        self.assertIs(Patterns([], None).predict(None, prior), prior)

    def test_require_the_same_pattern_to_lose_amount_and_peak(self):
        from normal_parts.site_region_patterns import score

        low = np.ones((4, 2), "f")
        observed = low.copy()
        observed[0, 0] = 0.1
        observed[3, 1] = 0.1
        self.assertEqual(score(low, observed), 1)
