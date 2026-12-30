import unittest

import numpy as np

from normal_parts import site_pair_margins as margins


class PairMarginsTest(unittest.TestCase):
    def test_missing_body_abstains(self):
        image = np.zeros((120, 300, 3), "B")
        image[20:100, 200:260] = 180
        self.assertIsNone(margins.observe(image))
        self.assertEqual(margins.review([image[None]] * 3, 0), {})

    def test_measurement_tracks_attachment_in_local_coordinates(self):
        image = np.zeros((120, 300, 3), "B")
        image[20:100, 20:80] = 180
        image[10:90, 220:280] = 180
        image[49:54, 80:220] = (120, 90, 180)
        _, mask, sample, _, width = margins.observe(image)
        np.testing.assert_allclose(sample, [79, 79, -8.5, 1.5, 120, 90, 180], atol=0.1)
        self.assertTrue(mask[51, 150])
        self.assertAlmostEqual(width, 5)
        reverse = margins.observe(image[:, ::-1])[2]
        np.testing.assert_allclose(reverse[2:4], sample[2:4][::-1], atol=0.1)

    def test_quantiles_limit_growth_and_shrinkage(self):
        pair = np.array([[30, 50, 20, 40, 0, 800], [150, 50, 20, 60, 0, 1200]])
        mask = np.zeros((100, 180), bool)
        mask[49:52, 40:140] = True
        obs = pair, mask, np.array([40, 60, 0, 0]), 0, 3
        pred = np.array([[60, 20, 20, 40, 20], [40, 30, 10, 30, 30]])
        out = margins.outline(obs, pred)
        self.assertTrue(out[15, 30] and out[75, 150] and out[50, 90])
        self.assertFalse(out[85, 30] or out[25, 150])
        control = margins.outline(obs, pred, bounded=False)
        self.assertTrue(control[85, 30] and control[25, 150])
        np.testing.assert_array_equal(mask[49:52, 40:140], True)
