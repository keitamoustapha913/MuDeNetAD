import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.component_damage import (
    ComponentDamage,
    SurfaceNet,
    align,
    damage,
    project,
    view,
)


class ComponentDamageTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(
            0, 256, (150, 240, 3), dtype="uint8"
        )
        self.boxes = np.array(
            [[60.0, 70.0, 70.0, 80.0, 0.0], [185.0, 70.0, 70.0, 80.0, 0.0]]
        )
        self.surface = Mock(vertical=False, heights=np.array([80.0]))
        self.surface.boxes.return_value = self.boxes
        self.model = ComponentDamage(
            self.surface.heights,
            np.zeros((1, 80, 80, 3), "uint8"),
            70.0,
            3.0,
            Mock(),
            2.7,
        )

    def test_patch_reprojection_rotated_and_mirrored(self):
        for i, b in enumerate(self.boxes):
            b[4] = 22
            im = np.zeros_like(self.image)
            im[57:76, int(b[0]) - 24 : int(b[0]) - 4] = 255
            patch_mask = view(im, b, i)[:, :, 0] > 128
            recovered = project(patch_mask, b, i, im.shape[:2])
            gt = im[:, :, 0] > 128
            self.assertGreater((gt & recovered).sum() / (gt | recovered).sum(), 0.88)

    def test_local_registration_recovers_expanded_boxes(self):
        for i, b in enumerate(self.boxes):
            ref = view(self.image, b, i)
            altered = b + [11, 5, 22, 10, 0]
            actual = align(self.image, altered, i, ref, b[2:4])
            np.testing.assert_allclose(actual, b, atol=1)

    def test_only_connected_support_grows(self):
        q = np.zeros((40, 40), "f")
        q[12:16, 12:16] = 4
        q[16:19, 12:16] = 2
        q[25:28, 25:28] = 2
        self.model.net.raw.side_effect = [q, np.zeros_like(q)]
        mask = self.model.predict(self.surface, self.image)
        self.assertTrue(mask[64, 47])
        self.assertFalse(mask[86, 74])
        self.assertFalse(mask[:, 120:].any())

    def test_rotated_frame_returns_original_shape(self):
        self.surface.vertical = True
        q = np.zeros((40, 40), "f")
        q[17:24, 17:24] = 6
        self.model.net.raw.return_value = q
        mask = self.model.predict(self.surface, np.rot90(self.image, -1))
        self.assertEqual(mask.shape, (240, 150))
        self.assertTrue(np.rot90(mask)[70, 60])

    def test_speck_and_unreliable_layout_abstain(self):
        q = np.zeros((40, 40), "f")
        q[10, 10] = 7
        self.model.net.raw.return_value = q
        self.assertIsNone(self.model.predict(self.surface, self.image))
        self.surface.boxes.return_value = self.boxes[:1]
        self.assertIsNone(self.model.predict(self.surface, self.image))
        self.assertIsNone(
            ComponentDamage.learn(self.surface, [self.image] * 10, [self.image] * 5, 42)
        )
        self.assertIsNone(ComponentDamage.learn(None, [], [], 42))

    def test_corruption_weights_visible_changes(self):
        crop = self.image[:64, :64].copy()
        for seed in range(12):
            altered, target = damage(crop, np.random.default_rng(seed))
            self.assertEqual(altered.dtype, np.uint8)
            self.assertTrue(np.all((target >= 0) & (target <= 1.00001)))
            self.assertTrue(np.array_equal(altered[target == 0], crop[target == 0]))

    def test_fit_does_not_use_validation_appearance_for_reference(self):
        train = [np.full_like(self.image, 90)] * 8
        val = [np.full_like(self.image, 160)] * 4
        net = Mock()
        net.raw.return_value = np.full((40, 40), 4.0, "f")
        state = torch.random.get_rng_state()
        with patch.object(SurfaceNet, "learn", return_value=net) as learn:
            model = ComponentDamage.learn(self.surface, train, val, 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        x = learn.call_args.args[0]
        self.assertEqual(x.shape, (16, 80, 80, 6))
        self.assertTrue((x == 90).all())
        self.assertEqual(model.limit, 4)
        self.assertTrue((model.references == 90).all())
