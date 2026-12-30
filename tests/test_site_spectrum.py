import unittest

import numpy as np
import torch

from normal_parts import site_spectrum as sp


class SpectrumTests(unittest.TestCase):
    def test_patch_centers_and_frequency(self):
        image = np.zeros((48, 64), np.uint8)
        f = sp.patch_features(image)
        self.assertEqual(f.shape, (3, 5, 30))
        self.assertFalse(f.any())
        image[:, ::4] = 255
        spectrum = sp.patch_features(image)
        self.assertEqual(spectrum[0, 0, 2::2].argmax() + 2, 8)
        np.testing.assert_allclose(
            spectrum[0, 0, 2::2], sp.patch_features(image.T)[0, 0, 2::2], atol=0.01
        )

    def test_fit_is_repeatable_and_preserves_rng(self):
        x = np.random.default_rng(42).random((4, 4, 8, 2), dtype=np.float32)
        y = x[..., 0] > 0.5
        initial = torch.get_rng_state()
        a = sp.fit_classifier(x, y, 7)(x)
        b = sp.fit_classifier(x, y, 7)(x)
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))
        np.testing.assert_array_equal(a, b)
        self.assertGreater(((a > 0.5) == y).mean(), 0.95)

    def test_component_calibration(self):
        field = np.zeros((8, 8), np.float32)
        self.assertEqual(sp.areas(field), [0, 0])
        field[:4, :4] = 1
        field[-2:, -2:] = 1
        self.assertEqual(sp.limits([field, field]), (8, 2))

    def test_projection_and_compact_exclusion(self):
        texture, combined = sp.visible(
            np.ones((3, 5), np.float32), (48, 64), [(1, 3, 4)], 2
        )
        self.assertTrue(texture[12:36, 12:52].all())
        self.assertFalse(texture[4, 3])
        self.assertTrue(combined[4, 3])
        self.assertFalse(combined[-1, -1])

    def test_compact_alarm_keeps_broad_decision(self):
        mask = np.ones((96, 96), bool)

        def run(compact):
            return sp.refine(
                np.zeros((9, 9), np.float32),
                (2, 3),
                mask,
                compact,
                [],
                4,
                np.zeros((48, 48), np.uint8),
                [(0.2, 0.3, 10, 10, 0, 15)],
                [12, 18],
                4,
                0.5,
            )

        self.assertTrue(run(True)[-1].all())
        local = run(False)[-1]
        self.assertTrue(local[20, 20])
        self.assertFalse(local[0, 0])

    def test_sparse_replacements_leave_other_images_alone(self):
        base = np.array([[8, 5, 3], [2, 1, 1]])
        truth = np.zeros((2, 4, 4), bool)
        truth[1, 2, 2] = True
        counts = sp.combine(base, {1: (truth[1],) * 4}, truth)
        np.testing.assert_array_equal(counts[:, 0], base)
        self.assertTrue((counts[0] == base[0]).all())
        self.assertTrue((counts[1, 1:] == 1).all())
