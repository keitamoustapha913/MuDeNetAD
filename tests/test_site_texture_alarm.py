import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_material_reconstruction import describe
from normal_parts.site_texture_alarm import (
    TextureAlarm,
    agreement,
    alarm_field,
    examples,
    train_alarm,
)
from normal_parts.site_texture_loss_check import irregular


class TextureAlarmTests(unittest.TestCase):
    def setUp(self):
        self.images = np.random.default_rng(42).integers(
            256, size=(4, 96, 96, 3), dtype="B"
        )
        self.regions = [np.ones((24, 24), bool)]

    def test_irregular_edit_preserves_distant_pixels(self):
        image = self.images[0]
        changed, truth = irregular(image, np.random.default_rng(42))
        self.assertTrue(truth[48, 48])
        self.assertFalse(truth[0].any())
        np.testing.assert_array_equal(changed[:10], image[:10])
        self.assertFalse(np.array_equal(changed, image))

    def test_examples_include_clean_and_modified_crops(self):
        samples, truth = examples(self.images, self.regions, 7, n=8)
        self.assertEqual(samples.shape, (8, 24, 24, 15))
        self.assertFalse(truth[::4].any())
        self.assertEqual(np.count_nonzero(truth.sum((1, 2))), 6)

    def test_network_is_dense_and_training_preserves_rng(self):
        before = torch.random.get_rng_state()
        net = train_alarm(self.images, self.regions, 42, steps=1)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        field = alarm_field(net, describe(self.images[0]))
        self.assertEqual(field.shape, (24, 24))
        self.assertTrue(np.isfinite(field).all())

    def test_pair_requires_agreement_at_same_location(self):
        with patch(
            "normal_parts.site_texture_alarm.alarm_field",
            side_effect=[np.array([[5, 2], [3, 1]]), np.array([[1, 2], [4, 6]])],
        ):
            result = agreement([None, None], None)
        np.testing.assert_array_equal(result, [[1, 2], [3, 1]])

    def test_scale_uses_training_only_limit_also_uses_validation(self):
        parts = [(np.ones((12, 12), bool), 0)]
        bank = [np.array([[i, i * 10.0] for i in [1, 3]]) for _ in range(3)]
        bank.append(np.array([[100, 1000.0], [1, 10.0]]))
        with (
            patch("normal_parts.site_texture_alarm.train_alarm"),
            patch("normal_parts.site_texture_alarm.train_boundary"),
            patch(
                "normal_parts.site_texture_alarm.signals",
                side_effect=[[row] for row in bank],
            ),
        ):
            model = TextureAlarm.learn(
                parts, self.images[:3], self.images[3:], 42, "fused"
            )
        np.testing.assert_allclose(model.scales[0], [1, 10])
        self.assertEqual(model.limits[0], 200)

    def test_no_model_or_preserve_prior(self):
        self.assertIsNone(TextureAlarm.learn([], self.images, [], 42))
        self.assertIsNone(TextureAlarm.learn([], self.images, self.images, 42))
        prior = np.ones((96, 96), bool)
        self.assertIs(TextureAlarm([], None, [], None, []).predict(None, prior), prior)
