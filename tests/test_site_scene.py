import unittest

import numpy as np

from normal_parts.site_scene import edits, features, prepare
from normal_parts.site_scene_results import apply, decisions


class SceneTest(unittest.TestCase):
    def test_features_independent_of_other_queries(self):
        bank = np.random.default_rng(42).normal(size=(12, 8, 8, 6)).astype("f")
        a = features(bank, bank[:1])
        b = features(bank, bank[:4])
        np.testing.assert_allclose(a, b[:1])
        self.assertTrue(np.isfinite(features(bank * 0, bank[:2])).all())

    def test_edits_leave_originals_intact(self):
        x = np.random.default_rng(7).normal(size=(6, 8, 8, 6)).astype("f")
        copy = x.copy()
        local, scene = edits(x)
        np.testing.assert_array_equal(x, copy)
        np.testing.assert_array_equal(local[: len(x)], x)
        self.assertTrue((scene != x).any((1, 2, 3)).all())

    def test_validation_gate_and_full_frame(self):
        r = {
            "area": 64,
            "scores": {"s": [-2, -1, -0.5, 1, 2]},
            "keys": ["a", "b", "c"],
            "n": 2,
        }
        rows = {"x": {"a": [3, 1, 1], "b": [0, 0, 0], "c": [64, 1, 1]}}
        self.assertEqual(
            apply(rows, {"x": r}, "s")["x"],
            {"a": [3, 1, 1], "b": [0, 0, 64], "c": [64, 64, 64]},
        )
        r["scores"]["s"][0] = 2
        self.assertFalse(any(decisions(r, "s").values()))

    def test_paired_training_inputs(self):
        x = np.random.default_rng(42).normal(size=(108, 8, 8, 6)).astype("f")
        (a, b), query = prepare(x, x[:3])
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(query.shape, (3, a.shape[-1]))

    def test_resize_cannot_raise_new_alarm(self):
        from normal_parts.site_scene import resize_warnings

        masks = [np.eye(3, dtype=bool), np.zeros((3, 3), bool), np.eye(3, dtype=bool)]
        result = list(resize_warnings(masks, [True, True, False]))
        self.assertTrue(result[0].all())
        self.assertFalse(result[1].any())
        np.testing.assert_array_equal(result[2], masks[2])
