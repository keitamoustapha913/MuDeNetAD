import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_roles as roles


class InventoryViewsTest(unittest.TestCase):
    def test_view_choice_follows_the_informative_measurements(self):
        # Both views have identical dimensions. Only one has a consistent minority.
        rng = np.random.default_rng(42)
        orders = np.stack([rng.permutation([-1.0, -1.0, 1.0]) for _ in range(90)])
        informative = orders[:, :, None] + rng.normal(0, 0.01, (*orders.shape, 1))
        for key in roles.VIEWS:
            banks = {
                v: informative if v == key else np.zeros_like(informative)
                for v in roles.VIEWS
            }
            state = torch.random.get_rng_state()
            choice, tree = roles.learn_view(
                {v: x[:72] for v, x in banks.items()},
                {v: x[72:] for v, x in banks.items()},
                42,
            )
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
            self.assertEqual(choice, key)
            self.assertEqual(sorted(roles.leaves(tree)), [1, 2])
            self.assertTrue(roles.detect(tree, np.ones((3, 1)), conf=False).all())

    def test_identical_group_counts_prefer_smaller_view(self):
        self.assertEqual(roles.choose({"radial": 3, "surface": 3}), "surface")

    def test_mobile_frames_preserve_the_radial_signature(self):
        image = np.random.default_rng(7).integers(256, size=(128, 160, 3), dtype="B")
        small = roles.mc.gray_image(image)
        points = np.array([[20.5, 20.0], [40.0, 32.0]])
        scales = [6.0, 13.125]
        with patch.object(roles, "landmarks", return_value=(small, points, scales)):
            frames = roles.mobile_frames(image, None, None)
        np.testing.assert_array_equal(
            roles.measurements(image, frames, "radial"),
            roles.signature(small, points, scales),
        )
        self.assertEqual(roles.measurements(image, frames, "surface").shape, (2, 8))

    def test_incomplete_sets_are_excluded_from_both_views(self):
        images = np.zeros((10, 80, 80, 3), "B")
        images[:2] = 1

        def locate(im):
            if im.any():
                return None
            return np.array([[[1.0, 0.0, 4.0], [0.0, 1.0, 4.0]]])

        self.assertIsNone(roles.complete(images, locate, (), require_all=True))
        result = roles.complete(images, locate, ())
        self.assertEqual(result["surface"].shape, (8, 1, 8))
        self.assertEqual(result["radial"].shape, (8, 1, 33))
        self.assertIsNone(roles.complete(images[:-1], locate, ()))

    def test_inference_only_measures_the_selected_view(self):
        model = roles.Roles()
        model.fixed = [(None, None, "radial", "tree")]
        model.mobile = None
        frames = np.ones((2, 2, 3))
        with (
            patch.object(roles, "fixed_frames", return_value=frames),
            patch.object(roles, "measurements") as measure,
        ):
            list(model.observations(None))
            measure.assert_called_once_with(None, frames, "radial")
