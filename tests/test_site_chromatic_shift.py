import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_chromatic_shift as shift


class ChromaticShiftTest(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((12, 14), "f")
        self.c = np.zeros_like(self.z)
        self.z[3:6, 3:6] = 8
        self.c[3:6, 3:6] = 25

    def test_features_encode_position_and_two_scales(self):
        image = np.full((35, 40, 3), 100, "B")
        x = shift.features(image)
        self.assertEqual(x.shape, (12, 14, 8))
        np.testing.assert_allclose(x[:, :, :3], x[:, :, 3:6])
        self.assertLess(x[0, 0, -1], x[-1, 0, -1])
        self.assertLess(x[0, 0, -2], x[0, -1, -2])

    def test_linear_color_ramp_does_not_trigger(self):
        image = np.full((35, 40, 3), [60, 90, 120], "B")
        with patch.object(shift, "score", return_value=self.z):
            self.assertEqual(shift.candidate(*shift.evidence(None, image)), (0, None))

    def test_equal_to_validation_limit_abstains(self):
        self.assertIsNone(shift.outline(self.z, self.c, 9, (35, 40), 0))

    def test_only_connected_support_grows(self):
        self.z[5:7, 5:7] = 4
        self.c[5:7, 5:7] = 12
        self.z[10, 10] = 9
        self.c[10, 10] = 40
        for shape in ((34, 40), (35, 41), (36, 42)):
            out = shift.outline(self.z, self.c, 3, shape, 0)
            self.assertEqual(out.shape, shape)
            self.assertTrue(out[18, 18])
            self.assertFalse(out[30, 30])

    def test_preserve_existing_warning_on_colorful_product(self):
        with patch.object(shift, "evidence") as evaluate:
            self.assertIsNone(shift.propose((None, 3, False), None, 45))
            evaluate.assert_not_called()

    def test_training_is_repeatable_and_keeps_rng_state(self):
        image = np.full((35, 40, 3), 90, "B")
        state = torch.get_rng_state()
        scores = [shift.score(shift.train_model([image], 7), image) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(*scores)

    def test_calibration_uses_normal_spread_and_largest_core(self):
        for value, quiet in [([50, 55, 60], True), ([50, 55, 180], False)]:
            image = np.full((35, 40, 3), value, "B")
            with (
                patch.object(shift, "train_model", return_value=None),
                patch.object(shift, "evidence", return_value=(self.z, self.c)),
            ):
                self.assertEqual(shift.fit([image], [image], 42), (None, 18, quiet))
