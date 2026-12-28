import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_exposure as exposure
from normal_parts import site_exposure_check as check


class TestExposure(unittest.TestCase):
    def setUp(self):
        self.images = np.zeros((8, 128, 160, 3), "B")
        self.images[::2, 24:104, 48:112] = 200

    def test_reproducible_mixture(self):
        images = exposure.downsample(self.images)
        state = torch.get_rng_state()
        m = exposure.fit(images, 7, steps=8)
        np.testing.assert_array_equal(m, exposure.fit(images, 7, steps=8))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(m.shape, (16, 20, 6))
        self.assertTrue((m[:, :, 0] < m[:, :, 1]).all())
        self.assertTrue((m[:, :, 2:4] > 0).all())
        np.testing.assert_allclose(m[:, :, 4:].sum(2), 1, atol=1e-6)

    def test_discovery_uses_observations(self):
        t = exposure.downsample(self.images)
        m = check.independent(t)
        self.assertLess(check.nll(m, t).mean(), check.nll(check.single(t), t).mean())
        region = exposure.discover(m, self.images)
        self.assertIsNotNone(region)
        self.assertTrue(region.region[64, 80])
        self.assertFalse(region.region[0, 0])
        self.assertIsNone(exposure.discover(check.single(t), self.images))
        m[:, :, 2:4] = 1
        self.assertIsNone(exposure.discover(m, self.images))

    def test_gap_between_variable_areas_does_not_drop_one_side(self):
        field = np.zeros((16, 20, 6), "f")
        field[:, :, 2:4] = 0.05
        field[:, :, 4:] = 0.5
        field[3:13, 2:9, 1] = 0.8
        field[3:13, 11:17, 1] = 0.8
        support = exposure.discover(field, self.images)
        self.assertTrue(support.region[64, 40])
        self.assertTrue(support.region[64, 110])
        self.assertFalse(support.region[0, 0])

    def test_no_duplicate_scale_votes(self):
        rows = np.float32([[12, 12, 9], [12, 12, 17], [16, 16, 9], [32, 32, 9]])
        np.testing.assert_array_equal(
            exposure.supported(rows, np.array([1, 1, 0, 1], bool)), [0, 0, 0, 0]
        )
        np.testing.assert_array_equal(
            exposure.supported(rows, np.ones(4, bool)), [1, 1, 1, 0]
        )

    def test_isolated_maximum_does_not_replace_agreeing_neighbors(self):
        region = np.ones((32, 32), bool)
        model = exposure.Surface(region, 10, 16, region, [], np.ones(2))
        rows = np.float32([[4, 4], [12, 12], [12, 16]])

        def outline(image, point, scale):
            result = np.zeros_like(region)
            result[tuple(point)] = True
            return result

        with (
            patch.object(exposure, "patches", return_value=rows),
            patch.object(
                exposure, "scores", return_value=np.float32([[0, 10], [0, 2], [0, 3]])
            ),
            patch.object(exposure, "local_outline", side_effect=outline),
        ):
            peak, adjacent = exposure.options(model, None, ~region)
        self.assertTrue(peak[4, 4])
        self.assertTrue(adjacent[12, 16])
        self.assertFalse(adjacent[4, 4])

    def test_existing_mask_is_unchanged(self):
        prior = np.eye(2, dtype=bool)
        self.assertTrue(
            all(x is prior for x in exposure.options(object(), None, prior))
        )
