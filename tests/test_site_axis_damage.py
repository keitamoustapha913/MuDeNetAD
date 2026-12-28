import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.site_axis_damage import (
    AxisDamage,
    axes,
    crops,
    distort,
    project,
    sides,
)


class AxisTests(unittest.TestCase):
    def test_learn_axis_without_direction_assumption(self):
        image = np.zeros((100, 180, 3), "B")
        image[45:56, 60:121] = 255
        model = SimpleNamespace(weights=np.arange(512), threshold=500, typical=[1])
        pose = axes(image, model)
        np.testing.assert_allclose(pose[0, :2], [90, 50])
        self.assertAlmostEqual(abs(pose[0, 2]), 1)
        self.assertAlmostEqual(pose[0, 3], 0)
        data = sides(crops(image, pose, 1))
        self.assertEqual(data.shape, (2, 1, 29, 57))
        self.assertTrue(torch.equal(data[0], data[1]))
        self.assertIsNone(axes(np.zeros_like(image), model))

    def test_back_project_each_direction(self):
        pose = np.array([40.0, 40.0, 0.0, 1.0, 14.0])
        field = np.zeros((29, 57), "f")
        field[14, 10] = 1
        for reverse, row in [(False, 50), (True, 30)]:
            marked = project((80, 80), pose, 1.0, reverse, field)
            self.assertEqual(marked.sum(), 1)
            self.assertTrue(marked[row, 40])

    def test_clean_examples_remain_in_classification_batch(self):
        batch = torch.rand(8, 1, 29, 57)
        images, y = distort(batch, segment=False)
        self.assertTrue(torch.equal(images[:8], batch))
        self.assertEqual(y.tolist(), [0] * 8 + [1] * 8)
        altered, target = distort(batch, segment=True)
        self.assertEqual(altered.shape, batch.shape)
        self.assertTrue(target[:, :, 0].sum() == 0)
        self.assertTrue((target[:, 14, -1] == 1).all())

    def test_preserve_prior(self):
        prior = np.eye(16, dtype=bool)
        check = AxisDamage(1, None, None, 0)
        for mask in check.options(None, None, prior).values():
            self.assertIs(mask, prior)


class FragmentTests(unittest.TestCase):
    def test_completion_excludes_visible_end(self):
        from normal_parts.site_axis_fragment import complete

        template = np.ones((3, 7), bool)
        mask = complete(
            template, 9, np.array([12, 10]), np.array([1.0, 0.0]), 1.0, (20, 25)
        )
        self.assertEqual(mask.sum(), 12)
        self.assertTrue(mask[9:12, 7:11].all())
        self.assertFalse(mask[10, 12])
        self.assertIsNone(complete(template, 0, np.zeros(2), np.ones(2), 1.0, (20, 25)))

    def test_direction_tracks_thin_extension(self):
        from normal_parts.site_axis_fragment import direction

        im = np.zeros((80, 80, 3), "B")
        im[40, 50:66] = 255
        u, power = direction(im, np.array([40.0, 40.0]), 10)
        np.testing.assert_allclose(u, [1, 0], atol=0.04)
        self.assertGreater(power, 80)

    def test_weak_direction_retains_multiple_plausible_orientations(self):
        from unittest.mock import patch

        from normal_parts.site_axis_fragment import Fragment

        image = np.zeros((80, 80, 3), "B")
        image[38:42, 38:42] = 255
        model = SimpleNamespace(weights=np.arange(512), threshold=500)
        fragment = Fragment(np.ones((5, 10), bool), np.zeros_like(image), 1.0)
        with patch(
            "normal_parts.site_axis_fragment.direction",
            return_value=(np.array([1.0, 0.0]), 5.0),
        ):
            mask = fragment.predict(model, image, np.ones((80, 80), bool))
        self.assertGreater(mask.sum(), 35)
        self.assertLess(mask.sum(), 150)
        self.assertLess(np.where(mask)[1].mean(), 40)
