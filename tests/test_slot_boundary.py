import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.axis_completion import Pose
from normal_parts.slot_boundary import FragmentModel, limit_extension
from normal_parts.slot_boundary import patch as crop
from normal_parts.slot_boundary_results import replay


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.part = Pose(
            np.array([20.0, 20.0]), np.array([0.0, 1.0]), np.array([3.0, 6.0]), 100
        )

    def test_limit_only_the_extension(self):
        mask = np.zeros((40, 40), bool)
        mask[10:35, 20] = True
        slot = np.zeros_like(mask)
        slot[24:30] = True
        expected = mask.copy()
        expected[30:] = False
        np.testing.assert_array_equal(
            limit_extension(mask, self.part, slot, 4), expected
        )

    def test_normalized_crop_and_rotation(self):
        image = np.zeros((60, 60, 3), "B")
        image[25, 20] = 150
        result = crop(image, self.part.center, self.part.axis, 33)
        self.assertEqual(result.shape, (33, 17, 3))
        self.assertEqual(result[16, 13, 0], 150)

    def test_translate_in_rotated_coordinates(self):
        atlas = SimpleNamespace(size=[5.0, 14.0])
        surface = SimpleNamespace(model=SimpleNamespace(atlas=atlas))
        model = FragmentModel(surface, None, torch.tensor([8.0, 2.0, 0.0]))
        recovered = model.reconstruct(None, self.part, self.part.axis, False)
        np.testing.assert_allclose(recovered.center, [22.0, 12.0])
        np.testing.assert_allclose(recovered.axis, self.part.axis)

    def test_keep_unrelated_prediction(self):
        model = FragmentModel(None, None, None)
        mask = np.eye(3, dtype=bool)
        new = np.ones_like(mask)
        with patch.object(
            model, "options", return_value={"before": mask, "neural": new}
        ):
            np.testing.assert_array_equal(model.predict(None, mask.copy()), new)
            np.testing.assert_array_equal(model.predict(None, ~mask), ~mask)

    def test_replay_checks_previous_reconstruction(self):
        rows = {"a": {"x": [20, 2, 5]}}
        opts = {"before": [2, 5], "neural": [1, 6]}
        data = {"a": {"images": {"x": [20, opts]}}}
        self.assertEqual(replay(rows, data, data)["a"]["x"], [20, 1, 6])
        self.assertEqual(rows["a"]["x"], [20, 2, 5])
        opts["before"] = [1, 5]
        with self.assertRaises(ValueError):
            replay(rows, data, data)
        with self.assertRaises(ValueError):
            replay(rows, data, {})
