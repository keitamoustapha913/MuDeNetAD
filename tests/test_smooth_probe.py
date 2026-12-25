import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.smooth_probe import response


class TestSmoothProbe(unittest.TestCase):
    def test_empty_and_low_contrast_have_no_proposal(self):
        image = np.zeros((200, 200, 3), "uint8")
        detector = Mock()
        for lines in (None, np.float32([[[10, 60, 130, 60]]])):
            detector.detect.return_value = (lines,)
            self.assertEqual(response(image, (0, 0, 180, 180), detector), (0, None))

    def test_orientation_and_texture(self):
        detector = Mock()
        detector.detect.return_value = (np.float32([[[10, 60, 130, 60]]]),)
        image = np.zeros((200, 200, 3), "uint8")
        image[65:71] = 210
        score, mask = response(image, (0, 0, 180, 180), detector)
        self.assertTrue(mask[68, 100])
        self.assertFalse(mask[90, 100])
        image[65:71, ::2] = 160
        self.assertLess(response(image, (0, 0, 180, 180), detector)[0], score)
