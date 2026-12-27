import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.mosaic_mass import Support, components


class SupportTest(unittest.TestCase):
    def test_isolated_and_joined(self):
        x = np.full((5, 5), -1.0, dtype="f")
        x[0, 0] = 3
        x[3:, 3:] = 1
        mass = components(x)
        self.assertEqual(mass[0, 0], 3)
        self.assertEqual(mass[4, 4], 4)
        self.assertEqual(mass[1, 1], 0)

    @patch("normal_parts.mosaic_mass.scores")
    def test_calibration(self, score):
        score.return_value = torch.ones(5, 2, 32, 32)
        model = Support(None, None, None)
        self.assertTrue(torch.isfinite(model.scale).all())
        self.assertEqual(list(model.predict(None, (64, 80))), [{}] * 5)
        score.return_value = torch.ones(1, 2, 32, 32)
        score.return_value[0, 1] = 2
        result = next(model.predict(None, (64, 80)))
        self.assertEqual(
            set(result),
            {"raw_relation", "standard_relation", "raw_either", "standard_either"},
        )
        self.assertEqual(result["raw_either"].shape, (64, 80))
