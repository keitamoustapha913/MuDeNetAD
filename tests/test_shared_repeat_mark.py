import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import shared_repeat_mark as marks
from normal_parts.shared_repeat_mark_report import validate


class RepeatedMarkTest(unittest.TestCase):
    def test_preserve_requires_containment_and_existing_warning(self):
        old = np.eye(5, dtype=bool)
        expanded = old.copy()
        expanded[0, 2] = True
        self.assertIs(marks.preserve(old, expanded), expanded)
        expanded[2, 2] = False
        self.assertIs(marks.preserve(old, expanded), old)
        blank = np.zeros_like(old)
        self.assertIs(marks.preserve(blank, expanded), blank)

    def test_distances_scale_with_discovered_size(self):
        pts = np.array([[20, 20], [20, 25], [20, 26], [20, 35], [20, 36]])
        with patch.object(marks, "minima", return_value=pts):
            found = marks.neighbors(None, pts[0], 5)
        np.testing.assert_array_equal(found, pts[2:4])

    def test_rejected_peak_cannot_win(self):
        x = np.zeros((3, 9))
        x[:, -1] = [8, 2, 4]
        self.assertEqual(marks.strongest(x, np.array([False, True, True])), 2)
        self.assertIsNone(marks.strongest(x, np.zeros(3, bool)))

    def test_earlier_predictions_and_ineligible_photos(self):
        old = np.eye(3, dtype=bool)
        spot = Mock()
        check = marks.Repeat(spot, None, {})
        self.assertIs(check.options(None, old)["joint"], old)
        spot.proposals.assert_not_called()
        spot.proposals.return_value = {}
        old[:] = False
        self.assertIs(check.options(None, old)["joint"], old)
        self.assertIsNone(marks.Repeat.learn(None, [], 42))
        base = Mock()
        base.predict.return_value = old
        self.assertIs(marks.Inspector(base, None).predict(None), old)

    def test_intersect_secondary_masks_and_keep_original(self):
        image = np.zeros((80, 80, 3), "B")
        old = np.zeros(image.shape[:2], bool)
        center = np.array([25, 30])
        old[30, 25] = True
        learned = old.copy()
        learned[31, 25] = True
        extra = np.zeros_like(old)
        extra[50:52, 25] = True
        color = np.zeros_like(old)
        color[51:53, 25] = True
        spot = Mock()
        spot.proposals.return_value = {"joint": (center, 10)}
        check = marks.Repeat(spot, None, {"paired": None})
        with (
            patch.object(marks, "neighbors", return_value=np.array([[51, 25]])),
            patch.object(marks.companion, "score", return_value=np.ones(1)),
            patch.object(
                marks,
                "segment",
                side_effect=[(None, old), (None, color), (None, color)],
            ),
            patch.object(marks, "extent", side_effect=[learned, extra, extra]),
        ):
            result = check.options(image, np.zeros_like(old))
        np.testing.assert_array_equal(result["joint"], learned | (extra & color))
        self.assertEqual(old.sum(), 1)

    def test_shuffle_only_changes_references(self):
        data = (np.arange(30).reshape(10, 3), np.ones((10, 3)), np.arange(10) % 2)
        with (
            patch.object(marks.companion, "pairs", return_value=data),
            patch.object(marks.companion, "diagnostic") as diagnostic,
        ):
            validate({"solo": None, "paired": None}, None)
        x, y, t = diagnostic.call_args.args[1]
        self.assertIs(y, data[1])
        self.assertIs(t, data[2])
        self.assertFalse(np.array_equal(x, data[0]))
        np.testing.assert_array_equal(np.sort(x, axis=0), data[0])
