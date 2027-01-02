import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_inner_landmark as study


def item(y=40, x=40):
    c = np.full((80, 80, 3), 200, "B")
    c[y - 3 : y + 4, x - 3 : x + 4] = 10
    return c


class LandmarkTest(unittest.TestCase):
    def test_patch_and_projection_near_search_limit(self):
        for p in [(11, 40), (40, 69)]:
            c = item(*p)
            c[:6] = 0
            point, value = study.detect(c)
            np.testing.assert_array_equal(point, p)
            self.assertEqual(value, 10)
            region = study.crop(c, point)[:, :, 0] == 10
            np.testing.assert_array_equal(
                study.render(region, point, 80), c[:, :, 0] == 10
            )

    def test_rejects_scattered_or_uninformative_locations(self):
        for row in [
            [item(40, x) for x in [20, 60] * 8],
            [np.zeros_like(item())] * 16,
            [item()] * 15,
        ]:
            self.assertIsNone(study.Landmark.learn(row, [item()], 42))
        self.assertIsNone(study.Landmark.learn([item()] * 16, [], 42))

    def test_calibration_and_constrained_outline(self):
        net = torch.nn.Conv2d(3, 1, 1)
        with torch.no_grad():
            net.weight.zero_()
            net.bias.fill_(-0.5)
        with patch.object(study, "train", return_value=net):
            model = study.Landmark.learn([item() + 10] * 16, [item() + 5], 42)
        self.assertEqual(model.floor, 15)
        self.assertEqual(model.options(item() + 5, 80), {})
        result = model.options(item(), 80)
        self.assertNotIn("neural", result)
        self.assertEqual(result["free"].sum(), 441)
        np.testing.assert_array_equal(result["joint"], item()[:, :, 0] == 10)

    def test_keep_existing_mask(self):
        prior = np.eye(80, dtype=bool)
        with patch.object(study, "groups") as groups:
            self.assertIs(study.Check([], {}).options(None, prior)["joint"], prior)
            groups.assert_not_called()

    def test_training_preserves_random_state(self):
        state = torch.get_rng_state()
        net = study.train([study.crop(item(), (40, 40))], 4, 42)
        self.assertFalse(net.training)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
