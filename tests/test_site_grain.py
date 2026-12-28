import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from normal_parts.site_grain import Grain
from normal_parts.site_roughness import measure, residual_kernel


class GrainTest(unittest.TestCase):
    def test_blind_center(self):
        rng = np.random.default_rng(42)
        samples = rng.integers(0, 256, (12, 96, 96, 3), dtype="B")
        kernel = residual_kernel(samples, 7)
        np.testing.assert_array_equal(kernel, residual_kernel(samples, 7))
        self.assertEqual(kernel[2, 2], 1)
        # Reconstruct a pixel twice while changing only its hidden value.
        a = samples[0].astype("f")
        b = a.copy()
        b[50, 50] += 50
        first = a - cv.filter2D(a, -1, kernel)
        second = b - cv.filter2D(b, -1, kernel)
        np.testing.assert_allclose(first[50, 50], second[50, 50], atol=1e-4)

    def test_invalid_width(self):
        for size in (0, 6, 19):
            with self.assertRaises(ValueError):
                measure(np.zeros((96, 96, 3), "B"), size)

    def test_training_requires_support_and_calibration(self):
        self.assertIsNone(Grain.learn(None, [], [], 42))
        self.assertIsNone(Grain.fit(object(), [1], [], 42))

    @patch("normal_parts.site_grain.crops")
    def test_agreement_and_preservation(self, crops):
        prior = np.zeros((12, 12), bool)
        small, broad = prior.copy(), prior.copy()
        small[1:4, 1:4] = True
        broad[3:7, 3:7] = True
        a, b = Mock(), Mock()
        a.inspect.return_value = [small]
        b.inspect.return_value = [broad]
        model = Grain(a, b)
        outputs = model.options(None, prior)
        self.assertEqual(outputs[-1].sum(), 1)
        self.assertTrue(outputs[-1][3, 3])
        prior[0, 0] = True
        self.assertTrue(all(result is prior for result in model.options(None, prior)))
        crops.assert_called_once()
