import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_accessible_area import AccessibleArea, features, fit


class AreaTests(unittest.TestCase):
    def setUp(self):
        self.images = np.zeros((4, 64, 80, 3), "B")
        self.frames = [(np.array([5, 4]), np.eye(2), np.array([60, 50]))] * 4
        self.margins = np.zeros((2, 2))
        self.prior = np.ones((64, 80), bool)
        self.prior[:, :40] = False
        self.mobile = SimpleNamespace(
            compact=SimpleNamespace(
                pattern=np.ones((6, 6)), population=SimpleNamespace(count=2)
            ),
            space=SimpleNamespace(model=self.occupancy),
        )

    @staticmethod
    def occupancy(x):
        y = torch.ones((1, 2, *x.shape[-2:]))
        y[:, 1, :, 10:] = -1
        return y

    def test_feature_grid_and_rng(self):
        x = features(self.images)
        self.assertEqual(x.shape, (4, 5, 16, 20))
        self.assertTrue((x[:, 3, 0] == -1).all())
        self.assertTrue((x[:, 4, :, -1] == 1).all())
        state = torch.random.get_rng_state()
        net = fit(self.images, self.frames, self.margins, 42, steps=1)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(net(x).shape, (4, 1, 16, 20))

    def test_keep_existing_local_and_unrelated_broad_predictions(self):
        model = AccessibleArea(self.margins, None)
        for mask in (~self.prior, np.zeros_like(self.prior)):
            self.assertIs(model.predict(self.mobile, self.images[0], mask), mask)

    def test_preserve_occupied_pixels_and_clip_to_frame(self):
        model = AccessibleArea(self.margins, None)
        with patch(
            "normal_parts.site_accessible_area.frame", return_value=self.frames[0]
        ):
            mask = model.predict(self.mobile, self.images[0], self.prior)
        self.assertTrue(mask[20, 50])
        self.assertFalse(mask[20, 30])
        self.assertFalse(mask[0, 50])

    def test_invalid_frame_or_no_space(self):
        model = AccessibleArea(self.margins, None)
        self.assertIsNone(
            AccessibleArea.learn(SimpleNamespace(space=None), self.images, 42)
        )
        with patch("normal_parts.site_accessible_area.frame", return_value=None):
            self.assertIsNone(AccessibleArea.learn(self.mobile, self.images, 42))
            self.assertIs(
                model.predict(self.mobile, self.images[0], self.prior), self.prior
            )
