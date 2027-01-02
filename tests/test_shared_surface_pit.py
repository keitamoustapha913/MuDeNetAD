import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_surface_pit import (
    Review,
    Surface,
    direction,
    locate,
    patch_at,
    project,
    run,
    samples,
    scores,
)


class PitTests(unittest.TestCase):
    def test_learned_direction_follows_channel_permutations(self):
        rng = np.random.default_rng(42)
        rings = rng.normal(size=(10, 60, 3)) * [2, 10, 5] + [10, 80, 40]
        axis = direction(rings)
        self.assertAlmostEqual(np.linalg.norm(axis), 1)
        self.assertGreater(axis @ rings.mean((0, 1)), 0)
        np.testing.assert_allclose(direction(rings[:, :, [2, 0, 1]]), axis[[2, 0, 1]])

    def test_flat_surface_and_isolated_dark_mark(self):
        crop = np.full((80, 80, 3), 140, "B")
        self.assertEqual(locate(crop), (40, 40))
        crop[28:31, 40:43] = 20
        self.assertEqual(locate(crop), (29, 41))
        patch = patch_at(crop, locate(crop))
        values = scores(samples(patch), np.array([0.0, 0.0, 1.0]))
        self.assertTrue(np.all(np.diff(values) < 0))

    def test_project_clips_at_crop_edges(self):
        for point in [(0, 0), (79, 79), (14, 64)]:
            crop = np.zeros((80, 80, 3), "B")
            crop[point] = 255
            self.assertTrue((patch_at(crop, point)[16, 16] == 255).all())
            mask = np.zeros((33, 33), bool)
            mask[16, 16] = True
            np.testing.assert_array_equal(project(mask, point, 80), crop[:, :, 0] > 0)

    def test_one_scale_cannot_trigger_joint_mask(self):
        model = Surface(np.ones(3), np.ones(4), None)
        crop = np.zeros((80, 80, 3), "B")
        with (
            patch(
                "normal_parts.shared_surface_pit.scores",
                return_value=np.array([2, 2, 1, 2]),
            ),
            patch(
                "normal_parts.shared_surface_pit.run", return_value=np.ones((33, 33))
            ),
        ):
            self.assertEqual(set(model.masks(crop, 80)), {"fine", "broad"})

    def test_skip_existing_warning(self):
        prior = np.eye(10, dtype=bool)
        self.assertIs(Review([], {}).options(None, prior)["joint"], prior)

    def test_rotation_average_preserves_coordinate_frame(self):
        net = torch.nn.Conv2d(3, 1, 3, padding=1)
        crop = np.random.default_rng(42).integers(256, size=(33, 33, 3), dtype="B")
        u = np.array([0, 1, 0])
        a = run(net, crop, u)
        b = run(net, np.rot90(crop).copy(), u)
        np.testing.assert_allclose(np.rot90(a), b, atol=2e-6)
