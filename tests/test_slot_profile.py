import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.axis_completion import Pose
from normal_parts.slot_profile import EndProfile, profile, project
from normal_parts.slot_profile_results import extend


class ProfileTests(unittest.TestCase):
    def setUp(self):
        ref = np.zeros((25, 49, 3), "B")
        ref[11:14, 17:32] = 200
        ref[8:17, 29:32] = 200
        ref[9:16, 17:20] = 200
        self.atlas = SimpleNamespace(
            r=12,
            start=8,
            size=[2, 5],
            reference=ref,
            foreground=lambda im: im[:, :, 0] > 100,
        )

    def test_brightness_invariance_and_end_order(self):
        im = self.atlas.reference
        normal = profile(self.atlas, im)
        self.assertEqual(normal, profile(self.atlas, im // 2))
        self.assertEqual(normal[0], 9)
        self.assertEqual(normal[3], 7)
        self.assertEqual(profile(self.atlas, im[:, ::-1]), normal[3:] + normal[:3])

    def test_rotated_end_projection(self):
        pose = Pose(np.array([20, 20]), np.array([0.0, 1.0]), None, 0)
        first = project(self.atlas, pose, 0, (40, 40))
        second = project(self.atlas, pose, 1, (40, 40))
        self.assertTrue(first[26, 20])
        self.assertTrue(second[14, 20])
        self.assertFalse((first & second).any())

    def test_previous_prediction_kept(self):
        model = EndProfile(None, None, None, None, {})
        previous = np.eye(3, dtype=bool)
        self.assertIs(model.predict(None, previous), previous)

    @patch("normal_parts.slot_profile.SlotSurface.learn", return_value=None)
    def test_no_recurring_components(self, fit):
        self.assertIsNone(EndProfile.learn([], [], 7))

    def test_apply_only_to_empty_predictions(self):
        rows = {"a": {"x": [20, 0, 0], "y": [30, 0, 2]}}
        d = {
            "a": {
                "images": {
                    "x": [20, {"neural": [3, 6]}],
                    "y": [30, {"neural": [8, 10]}],
                }
            }
        }
        self.assertEqual(extend(rows, d, d)["a"], {"x": [20, 3, 6], "y": [30, 0, 2]})
        self.assertEqual(extend(rows, d, d, "fixed"), rows)
        with self.assertRaises(ValueError):
            extend(rows, d, {})
        d["a"]["images"]["x"][0] = 19
        with self.assertRaises(ValueError):
            extend(rows, d, d)
