import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.enclosed_space import spaces
from normal_parts.space_control import check, probes


class SpaceTest(unittest.TestCase):
    def test_control_holds_surroundings_fixed(self):
        val = np.random.default_rng(42).integers(0, 255, (4, 80, 80, 3), dtype=np.uint8)
        entry = (0, None, 100, np.ones((10, 10), np.uint8), (35, 35))
        with patch("normal_parts.space_control.discover", return_value=[entry]):
            clean, edited, warning, opening = next(probes(val))
            np.testing.assert_array_equal(clean[~opening], edited[~opening])
            self.assertTrue((clean[opening] != edited[opening]).any())
            self.assertTrue(warning[opening].all())
            self.assertEqual(check(None, val)[1.0], [1, 100, 0, 1, 100, 0])

    def test_only_enclosed_regions_are_candidates(self):
        image = np.zeros((100, 100, 3), np.uint8)
        warning = np.zeros(image.shape[:2], bool)
        warning[40:60, 40:60] = True
        image[warning] = 200
        image[45:55, 45:55] = 0
        net = lambda x: torch.tensor(5.0)
        rows = list(spaces(net, image, warning))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(m.sum() == 100 and r == 1 for _, _, r, m in rows))
        image[40:50, 46:50] = 0
        self.assertFalse(list(spaces(net, image, warning)))
