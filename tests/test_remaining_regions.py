import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import remaining_regions as model
from normal_parts.remaining_regions_results import compare


class RemainingTests(unittest.TestCase):
    def test_histogram_ignores_outside_and_scales_with_samples(self):
        image = np.zeros((64, 64, 3), "B")
        mask = np.zeros(image.shape[:2], bool)
        mask[:32] = True
        image[32:] = 200
        hist = model.histogram([image], mask)
        self.assertEqual(hist[50, 50, 50], 0)
        self.assertAlmostEqual(float(hist.sum()), 2048, places=2)
        image[32:] = 0
        image[10:20, 10:20] = 100
        out = model.outline(image, mask, hist, 1)
        self.assertTrue(out[15, 15])
        self.assertFalse(out[2, 2])
        np.testing.assert_array_equal(out, model.outline(image, mask, 2 * hist, 2))

    def test_constant_color_fallback(self):
        mask = np.eye(16, dtype=bool)
        image = np.zeros((16, 16, 3), "B")
        self.assertIs(model.outline(image, mask, np.ones((64,) * 3, "f"), 1), mask)

    def test_agreement_required_at_one_point(self):
        values = np.zeros((2, 12, 12), "f")
        values[0, 2, 2] = 2
        values[1, 3, 3] = 2
        mask = np.ones((36, 36), bool)
        params = [(mask, lambda _: values, np.ones(2), np.ones((64,) * 3, "f"), 2)]
        image = np.zeros((*mask.shape, 3), "B")
        self.assertIsNone(model.proposals(image, params))
        values[1, 2, 2] = 1.25
        peak, options = model.proposals(image, params)
        self.assertEqual(peak, 1.25)
        self.assertTrue(all(m.sum() == 9 for m in options))

    def test_replay_preserves_broad_masks(self):
        record = {
            "limits": [[1, 2]],
            "test": {"x": [1.1, [10, 4, 8], [10, 2, 2], [10, 6, 6]]},
        }

        def replay(a):
            return compare({"x": (10, [[0, 0], [0, 0], [0, a], [0, 0]])}, record)["x"][
                1
            ]

        self.assertEqual(replay(0)[-1], [6, 6])
        self.assertEqual(replay(16)[-1], [6, 6])
        self.assertEqual(replay(17)[-1], [0, 17])
        self.assertEqual(replay(17)[2], [6, 6])
        record["test"]["x"][0] = 1
        with self.assertRaises(ValueError):
            replay(0)

    def test_live_area_rule(self):
        image = np.zeros((20, 20, 3), "B")
        rough = np.eye(20, dtype=bool)
        color = rough.copy()
        color[0, 0] = False
        with (
            patch.object(model, "learn", return_value=[]),
            patch.object(model, "proposals", return_value=(2, [rough, rough, color])),
        ):
            predict = model.inspector(None)
            self.assertIs(predict(image, rough), color)
            broad = ~rough
            self.assertIs(predict(image, broad), broad)

    def test_control_cannot_change_selected_product(self):
        record = {
            "limits": [[2, 2]],
            "test": {"x": [1.25, [8, 2, 4], [8, 3, 4], [8, 4, 4]]},
        }
        _, rows = compare({"x": (8, [[0, 0]] * 4)}, record, eligible=False)["x"]
        self.assertEqual(rows[:-1], [[0, 0]] * 6)
        self.assertEqual(rows[-1], [4, 4])

    def test_single_region_skipped_without_fitting(self):
        from pathlib import Path

        train = np.zeros((10, 100, 100, 3), "B")
        with (
            patch.object(model, "load_normals", return_value=train),
            patch.object(
                model.change_regions, "stable", return_value=[np.ones((100, 100), bool)]
            ),
            patch.object(model, "fit", return_value="fit") as fit,
        ):
            self.assertEqual(model.learn(Path(".")), [])
            fit.assert_not_called()
            self.assertEqual(model.learn(Path("."), include_single=True), ["fit"])
