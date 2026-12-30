import unittest

import numpy as np

from normal_parts.mobile_pitch import distances, field, outline, proportions, transform


class MobilePitch(unittest.TestCase):
    def test_dominant_frequency(self):
        image = np.tile(120 + 60 * np.cos(np.arange(64) * np.pi / 2), (64, 1)).astype(
            "B"
        )
        response = field(image, np.ones_like(image, bool))
        self.assertTrue(np.all(response[:, :, 0] == 8))
        self.assertTrue(np.all(response[:, :, 1] == 0))
        self.assertTrue(np.all(field(image, np.zeros_like(image, bool))[:, :, 3] == 0))

    def test_weaker_texture_can_match(self):
        bank = transform([[7, 20, 10, 1100, 100, 20]] * 4)
        q = np.array([[7, 10, 5, 1100, 100, 20], [6, 10, 5, 1100, 100, 20]])
        normal, unusual = distances(q, bank)
        self.assertEqual(normal, 0)
        self.assertGreater(unusual, 4)

    def test_measure_wide_tip(self):
        m = np.zeros((20, 40), "B")
        m[8:12, 4:36] = 200
        m[6:14, 30:36] = 200
        np.testing.assert_allclose(proportions([m], 100), [1.5, 2, 16])
        self.assertIsNone(proportions([m], 210))

    def test_reject_transverse_and_extend_toward_contrast(self):
        im = np.zeros((160, 240), "B")
        im[72:89, 172:190:2] = 200
        pts = np.array([[80, 72], [80, 88], [160, 72], [160, 88]])
        ratios = np.array([1.5, 2, 16])

        def masks(direction):
            return outline(im, [([6], pts, np.array(direction))], 0, ratios)

        self.assertIsNone(masks([0, 6]))
        base, full = masks([6, 0])
        self.assertTrue(full[base].all())
        self.assertTrue(full[80, 180])
        self.assertFalse(full[80, 60])
