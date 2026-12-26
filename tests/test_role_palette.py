from unittest import TestCase

import numpy as np

from normal_parts.role_palette import loss
from normal_parts.role_palette_results import counts


class PaletteTests(TestCase):
    def test_prefers_localized_colors_even_when_both_cover_the_landmark(self):
        image = np.zeros((32, 32, 3), np.uint8)
        image[10:22, 10:22] = 255
        points = np.array([[[16.0, 16.0]]])
        table = np.full(32**3, 0.1)
        table[-1] = 0.95
        good = loss(table, [image], points, 2)
        self.assertEqual(good, loss(table, [image], points, 2))
        self.assertLess(good, loss(np.full_like(table, 0.95), [image], points, 2))
        with self.assertRaises(ValueError):
            loss(table, [image, image], points, 2)

    def test_neural_count_has_priority_over_stationary_structure(self):
        record = {
            "images": {
                "a": [10, {"neural_repeat": [2, 4], "divider": [4, 8]}],
                "b": [8, {"divider": [1, 1]}],
                "c": [4, {}],
            }
        }
        self.assertEqual(
            counts(record), {"a": [10, 2, 4], "b": [8, 1, 1], "c": [4, 0, 0]}
        )

    def test_scoped_palette_selection(self):
        from unittest.mock import patch

        from normal_parts.palette_inspector import learn, palette_mode

        with patch(
            "normal_parts.palette_inspector.LocalTraceInspector.learn",
            side_effect=lambda *args: palette_mode.get(),
        ):
            self.assertEqual(learn([], [], 7, "hard"), "hard")
            self.assertIsNone(palette_mode.get())
        with patch(
            "normal_parts.palette_inspector.LocalTraceInspector.learn",
            side_effect=ValueError,
        ):
            with self.assertRaises(ValueError):
                learn([], [], 7, "soft")
            self.assertIsNone(palette_mode.get())

    def test_hard_loss_uses_decisions(self):
        image = np.zeros((32, 32, 3), np.uint8)
        image[10:22, 10:22] = 255
        points = np.array([[[16.0, 16.0]]])
        table = np.full(32**3, 0.49)
        table[-1] = 0.51
        self.assertAlmostEqual(loss(table, [image], points, 0, hard=True), 144 / 1024)
