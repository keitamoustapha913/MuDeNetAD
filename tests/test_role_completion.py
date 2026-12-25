import unittest

import numpy as np
import torch

from normal_parts.role_camera_check import references, translate
from normal_parts.role_completion import RoleCompletion, RolePolicy, patches, select
from normal_parts.set_completion import hide_one


class RoleCompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        shift = rng.normal(size=(64, 1, 2))
        points = np.array([[20, 30], [120, 30]]) + shift
        colors = np.tile(np.array([20, 220])[None, :, None], (len(points), 1, 192))
        ids = np.stack([rng.permutation(2) for _ in points])
        rows = np.arange(len(points))[:, None]
        cls.points = points[rows, ids]
        cls.colors = colors[rows, ids]
        cls.model = RoleCompletion.fit(cls.points, cls.colors, 42, steps=150)

    def test_patch_resolves_ambiguous_two_part_motion(self):
        visible, target = hide_one(self.points)
        views, _ = hide_one(self.colors)
        shift = np.array([170.0, -250.0])
        pred = self.model.predict(visible + shift, views)
        np.testing.assert_allclose(pred, target + shift, atol=1)
        wrong = self.model.predict(visible + shift, 240 - views)
        self.assertGreater(np.mean(abs(wrong[:, 0] - target[:, 0] - shift[0])), 100)

    def test_missing_appearance_is_never_an_input(self):
        image = np.zeros((80, 160, 3), np.uint8)
        pair = self.points[0]
        before = patches(image, pair, 8)
        x, y = np.rint(pair[0]).astype(int)
        image[y - 5 : y + 5, x - 5 : x + 5] = 255
        after = patches(image, pair, 8)
        self.assertFalse(np.array_equal(before[0], after[0]))
        np.testing.assert_array_equal(
            hide_one(before[None])[0][0], hide_one(after[None])[0][0]
        )

    def test_reordering_translation_and_seed_isolation(self):
        rng = np.random.default_rng(8)
        p = np.array([[10, 10], [100, 30], [25, 120]]) + rng.normal(size=(18, 3, 2))
        a = rng.integers(256, size=(18, 3, 192))
        state = torch.get_rng_state()
        net = RoleCompletion.fit(p, a, 3, steps=4)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        x, _ = hide_one(p)
        v, _ = hide_one(a)
        shift = rng.normal(size=(len(x), 1, 2)) * 20
        out = net.predict(x, v)
        np.testing.assert_allclose(
            net.predict(x[:, ::-1] + shift, v[:, ::-1]), out + shift[:, 0], atol=1e-4
        )
        with self.assertRaises(ValueError):
            net.predict(x, a)

    def test_identical_patch_control_has_no_absolute_position(self):
        model = RoleCompletion.fit(
            self.points, self.colors, 42, steps=2, appearance=False
        )
        visible, _ = hide_one(self.points)
        views, _ = hide_one(self.colors)
        # A learned constant offset is possible, but the control cannot
        # distinguish the two roles from a lone centered coordinate.
        offset = model.predict(visible, views) - visible[:, 0]
        np.testing.assert_allclose(offset, np.broadcast_to(offset[0], offset.shape))
        np.testing.assert_array_equal(
            model.predict(visible, views), model.predict(visible, 240 - views)
        )

    def test_calibration_only_and_motion_guard(self):
        prior = {"moved": True, "selected": "slots", "validation": {"slots": 3}}
        self.assertTrue(select(prior, 2))
        self.assertFalse(select(prior, 3))
        self.assertFalse(select({**prior, "moved": False}, 1))

    def test_photo_shift_and_eval_matching(self):
        im = np.zeros((8, 10, 3), np.uint8)
        im[2, 3] = 255
        changed = translate(im, (3, -1))
        self.assertTrue(changed[1, 6].all())
        points = np.array([[[3.0, 2.0], [5.0, 7.0]]])
        shifts = np.array([[3, -1]])
        found = np.array([[[8, 5], [6, 1]]])
        expected = references(found, points, shifts)
        np.testing.assert_array_equal(expected, [[[8, 6], [6, 1]]])

    def test_calibrated_policy_predicts_from_visible_data_alone(self):
        shifts = np.random.default_rng(75).normal(0, 60, (len(self.points), 1, 2))
        shifted = self.points + shifts
        policy = RolePolicy.fit(self.points, self.colors, shifted, self.colors, 42)
        self.assertTrue(policy.use_visual)
        visible, target = hide_one(shifted)
        views, _ = hide_one(self.colors)
        np.testing.assert_allclose(policy.predict(visible, views), target, atol=1)
        fixed = RolePolicy.calibrate(
            policy.coordinates, policy.visual, self.points, self.points, 0
        )
        self.assertFalse(fixed.use_visual)
        np.testing.assert_array_equal(
            fixed.predict(visible, views), fixed.predict_coordinates(visible)
        )
