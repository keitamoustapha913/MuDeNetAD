import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import item_film as model
from normal_parts.item_film_results import compare


class FilmTests(unittest.TestCase):
    def test_signed_score_distinguishes_background(self):
        group = model.items.sets.Group(2, 80, True, 0, 500, 2)
        bank = np.zeros((2, 96, 96, 3), "B")
        bank[0, :, :, 2] = 200
        with patch.object(model, "field", return_value=np.ones((2, 48, 48), "f")):
            center, raw, signed, _ = model.evidence([None, None], bank, group)
        np.testing.assert_array_equal(center, [1, 0])
        np.testing.assert_array_equal(raw[0], raw[1])
        np.testing.assert_array_equal(signed[0], raw[0])
        np.testing.assert_array_equal(signed[1], -raw[1])

    def test_same_item_must_pass_both_models(self):
        cfg = (0.9, (np.ones(2), np.ones(2)), 0)
        high = np.array([3, 3])
        self.assertFalse(model.decisions(1, high, np.array([2, 1]), cfg)[-1])
        self.assertFalse(model.decisions(0.8, high, high, cfg)[-1])
        self.assertTrue(model.decisions(0.9, high, high, cfg)[-1])

    def test_projection_maps_cell_centers_and_rejects_empty(self):
        frame = np.array([[1.5, 0, 10], [0, 1.5, 20]], "f")
        z = np.zeros((48, 48), "f")
        self.assertFalse(model.project(z, frame, (128, 128), 0).any())
        z[10:20, 10:20] = 2
        z[0, 0] = 4
        m = model.project(z, frame, (128, 128), 0)
        self.assertEqual(m.sum(), 400)
        self.assertTrue(m[50, 40])
        self.assertFalse(m[20, 10])

    def test_boundary_calibration_uses_inserted_pixels(self):
        z = np.array([[[-3, 1], [2, 4]]], dtype="f")
        t = np.array([[[0, 0], [1, 1]]])
        np.testing.assert_array_equal(z > model.boundary(z, t), t)

    def test_replay_preserves_empty_only_control(self):
        items = {"x": (10, [[2, 4]])}
        new = [10, 8, 9]
        record = {
            "limits": [[0.9, [2, 3], [1, 1], 0]],
            "test": {"x": [None, new, new, new, new]},
        }
        row = compare(items, record)["x"][1]
        self.assertEqual(row[-2:], [new[1:], [2, 4]])
        record["test"]["x"][2] = None
        with self.assertRaisesRegex(ValueError, "outside"):
            compare(items, record)

    def test_unqualified_category_preserves_input(self):
        with patch.object(model, "learn", return_value=[]):
            predict = model.inspector(None)
            old = np.zeros((100, 100), bool)
            self.assertIs(predict(np.zeros((100, 100, 3), "B"), old), old)
