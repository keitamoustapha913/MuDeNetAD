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

    def test_one_standard_error_prefers_original_if_close(self):
        from normal_parts.palette_uncertainty import decide

        data = np.array([[0.24, 0.24], [0.1, 0.3], [0.4, 0.4], [0.3, 0.3]])
        self.assertEqual(decide(data)["selected"], 0)
        data[0] += 0.2
        self.assertEqual(decide(data)["selected"], 1)
        with self.assertRaises(ValueError):
            decide(data[:, :1])

    def test_stable_choice_uses_same_table_as_replay(self):
        from unittest.mock import patch

        from normal_parts.role_palette import choose

        data = np.array([[0.24, 0.24], [0.1, 0.3], [0.4, 0.4], [0.3, 0.3]])
        with patch(
            "normal_parts.role_palette.candidates", return_value=(list("abcd"), data)
        ):
            self.assertEqual(choose(None, None, None, None, 1, 1, hard=True)[0], "b")
            self.assertEqual(
                choose(None, None, None, None, 1, 1, hard=True, stable=True)[0], "a"
            )
            data[0] += 0.2
            self.assertEqual(
                choose(None, None, None, None, 1, 1, hard=True, stable=True)[0], "b"
            )
