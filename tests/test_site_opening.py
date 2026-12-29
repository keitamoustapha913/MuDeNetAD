import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_opening as opening


class OpeningTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((160, 220, 3), 12, "B")
        self.image[20:140, 20:200] = 60
        self.frame = (
            np.array([20, 20], "f"),
            np.eye(2, dtype="f"),
            np.array([180, 120], "f"),
        )
        self.z = np.where(self.image[:, :, 0] < 20, 5.0, -5.0)
        self.z[60:90, 20:54] = 5

    def test_registration_resists_a_missing_section(self):
        d = opening.fitted_depth(self.frame, self.z)
        self.assertAlmostEqual(d[75, 24], 4, delta=1)
        self.assertLess(d[75, 18], 0)
        area, seed = opening.peak(d, self.z)
        self.assertGreater(area, 600)
        self.assertFalse(seed[75, 22])
        mask = opening.outline(d, self.z, seed)
        self.assertTrue(mask[75, 22])
        self.assertFalse(mask[75, 14])

    def test_distant_exterior_patch_does_not_join_opening(self):
        self.z[100:105, 160:165] = 5
        d = opening.depth(self.z.shape, self.frame)
        _, seed = opening.peak(d, self.z)
        self.assertFalse(opening.outline(d, self.z, seed)[102, 162])
        self.assertEqual(opening.peak(d, -np.ones_like(self.z)), (0, None))

    def test_decline_if_dark_regions_exist_inside(self):
        self.image[50:100, 60:120] = 12
        self.assertIsNone(opening.samples([self.image]))

    def test_healthy_samples_learn_exterior(self):
        data, upper = opening.samples([self.image])
        state = torch.get_rng_state()
        net = opening.fit(data, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        field = opening.field(opening.features(self.image), net, upper)
        self.assertGreater(field[2, 2], 2)
        self.assertLess(field[70, 70], 0)

    def test_preserve_large_warning_or_weak_candidate(self):
        with patch.object(
            opening, "candidates", return_value=[("fitted", 50, None, None, None)]
        ):
            for limit, area in [(50, 0), (0, 201)]:
                self.assertEqual(
                    opening.predict(self.image, area, None, 0, {"fitted": limit}, None),
                    {},
                )

    def test_matched_brightness_and_network_growth(self):
        from unittest.mock import Mock

        d = opening.depth(self.z.shape, self.frame)
        area, seed = opening.peak(d, self.z)
        candidates = [(key, area, seed, d, self.z) for key in ("brightness", "fitted")]
        edge = Mock()
        edge.predict.side_effect = lambda image, mask, width: mask
        with patch.object(opening, "candidates", return_value=candidates):
            masks = opening.predict(
                self.image, 0, None, 0, {"brightness": 0, "fitted": 0}, edge
            )
        self.assertEqual(edge.predict.call_count, 2)
        np.testing.assert_array_equal(masks["rough"], masks["brightness_rough"])
        self.assertGreater(masks["rough"].sum(), masks["fitted"].sum())
