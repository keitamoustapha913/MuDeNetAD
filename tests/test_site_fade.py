import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.site_fade import PathReview, field_fade, local_fade
from normal_parts.site_fade_results import apply


class TestFade(unittest.TestCase):
    def setUp(self):
        self.obs = np.full((120, 9, 3), [200, 110, 90], dtype="f")
        self.v = np.full((120, 9), -5, dtype="f")
        self.v[36:52, 3:6] = 4
        self.v[72:81, 3:6] = 4

    def test_two_sided_evidence(self):
        self.assertFalse(local_fade(self.obs, self.v, 0.1).any())
        self.obs[38:50, 4] = 100
        mask = local_fade(self.obs, self.v, 0.1)
        self.assertTrue(mask[36:52, 3:6].all())
        self.assertFalse(mask[72:].any())

    def test_ends_and_neutral_surface(self):
        self.obs[:9, 4] = 100
        self.assertFalse(field_fade(self.obs, self.v).any())
        self.obs[:] = 130
        self.assertFalse(field_fade(self.obs, self.v).any())

    def test_low_logit_cannot_select_background(self):
        self.obs[38:50, 4] = 100
        self.assertFalse(local_fade(self.obs, np.full_like(self.v, -2), 0.001).any())

    def test_detached_priority_and_existing_alarm(self):
        detached = Mock()
        old = np.eye(10, dtype=bool)
        detached.masks.return_value = {"matched": old}
        model = PathReview(None, detached, None)
        self.assertIs(model.supplement(None, old), old)
        detached.masks.assert_not_called()
        self.assertIs(model.supplement(None, np.zeros_like(old)), old)

    def test_replay_priority(self):
        old = {"a": [10, 0, 0]}
        orig = {"a": [10, {"local": [1, 2]}]}
        loose = {"a": [10, {"matched": [3, 4]}]}
        fade = {"a": [10, {"local": [5, 6]}]}
        self.assertEqual(apply(old, orig, loose, fade)["a"], [10, 3, 4])
        self.assertEqual(apply(old, orig, {"a": [10, {}]}, fade)["a"], [10, 5, 6])
        self.assertEqual(apply({"a": [10, 2, 2]}, orig, loose, fade)["a"], [10, 2, 2])
        with self.assertRaises(ValueError):
            apply(old, orig, loose, {"a": [12, {}]})
