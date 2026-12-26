import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.chroma_context import describe, residual
from normal_parts.region_repair import Extent, RepairInspector
from normal_parts.region_repair_results import material, mobile


class RepairTest(unittest.TestCase):
    def test_equal_brightness_preserves_inputs(self):
        image = np.full((24, 24, 3), 120, np.uint8)
        x, y = describe(image)
        image[:, :, 0] += 10
        image[:, :, 2] -= 10
        other, target = describe(image)
        np.testing.assert_array_equal(x, other)
        self.assertFalse(np.array_equal(y, target))

    def test_correlated_residual(self):
        params = torch.tensor([[3.0, 2.0, 0.0, 0.0, 1.0]], requires_grad=True)
        _, std = residual(params, torch.zeros((1, 2)))
        target = torch.tensor([[3.0 + float(std[0, 0].detach()), 3.0]])
        z, _ = residual(params, target)
        torch.testing.assert_close(z, torch.tensor([[1.0, 0.0]]))
        z.square().sum().backward()
        self.assertTrue(torch.isfinite(params.grad).all())

    def test_close_only_majority_and_only_inside_region(self):
        model = Mock()
        model.labels = np.indices((100, 100))[1] // 50
        model.coverage = np.ones(2)
        mask = model.labels == 0
        mask[49:52, 20:24] = False
        mask[49:52, 60:64] = True
        model.masks.return_value = {"local": mask}
        maps = Extent(model).masks(np.zeros((100, 100, 3), np.uint8))
        self.assertTrue(maps["51"][50, 22])
        np.testing.assert_array_equal(maps["51"][:, 50:], mask[:, 50:])

    def test_enlargement_preserved(self):
        prior = Mock()
        previous = np.eye(10, dtype=bool)
        prior.predict.return_value = previous
        color = Mock()
        color.masks.return_value = {"1.5_0.6_3": ~previous}
        larger = Mock()
        larger.matcher.masks.return_value = {"extended": previous}
        model = RepairInspector(prior, color=color, enlarged=larger)
        self.assertIs(model.predict(None), previous)

    def test_invalid_archive(self):
        prior = {"image": [10, 2, 6]}
        with self.assertRaises(ValueError):
            material(
                prior, {"images": {"image": [10, {"local": [2, 6], "51": [3, 7]}]}}
            )
        with self.assertRaises(ValueError):
            mobile(
                prior,
                {"images": {"image": [10, {}]}, "limits": {"max": [1, 2, 0]}},
                {"images": {"image": [10, {}]}},
            )
