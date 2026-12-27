import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.relink import Relink
from normal_parts.relink_results import replay


class TestRelink(unittest.TestCase):
    def setUp(self):
        self.model = Relink()
        self.model.bridge = Mock(cut=100, axis=1)
        self.model.shift = Mock()
        self.image = np.zeros((80, 40, 3), np.uint8)
        self.mask = np.eye(40, 80, dtype=bool)

    @patch("normal_parts.relink.inspect_span")
    def test_dim_span_leaves_terminal_cut_alone(self, inspect):
        inspect.return_value = 5, self.mask, None, np.array([120.0, 60.0, 50.0])
        self.model.bridge.options.return_value = {"type": self.mask.T}
        prior = np.zeros((80, 40), bool)
        actual = self.model.predict(self.image, prior)
        np.testing.assert_array_equal(actual, self.mask.T)
        self.model.bridge.options.assert_called_once_with(self.image, span_cut=70)
        self.assertEqual(self.model.bridge.cut, 100)
        self.model.bridge.options.return_value = {"missing": self.mask.T}
        self.assertIs(self.model.predict(self.image, prior), prior)

    @patch("normal_parts.relink.inspect_span")
    def test_vertical_span_uses_original_coordinates(self, inspect):
        inspect.return_value = 5, self.mask, [2, 4], None
        self.model.bridge.orient.return_value = self.image.swapaxes(0, 1)
        self.model.shift.project.return_value = {
            "learned": self.mask,
            "raw_center": self.mask,
        }
        opts = self.model.options(self.image)
        self.assertEqual(set(opts), {"learned"})
        np.testing.assert_array_equal(opts["learned"], self.mask.T)

    def test_preserve_prior(self):
        self.model.options = Mock()
        self.assertIs(self.model.predict(self.image, self.mask), self.mask)
        self.model.options.assert_not_called()

    def test_replay(self):
        rows = {"a": {"x": [8, 0, 0], "y": [8, 0, 1]}, "b": {}}
        data = {
            "a": {
                "report": 2.0,
                "images": {
                    k: [8, {"learned": [7, 9], "center": [5, 7]}] for k in rows["a"]
                },
            },
            "b": None,
        }
        self.assertEqual(
            replay(rows, data, data)["a"], {"x": [8, 7, 9], "y": [8, 0, 1]}
        )
        self.assertEqual(replay(rows, data, data, "center")["a"]["x"], [8, 5, 7])
        with self.assertRaises(ValueError):
            replay(rows, data, {"a": None, "b": None})
        del data["a"]["images"]["x"]
        with self.assertRaises(ValueError):
            replay(rows, data, data)
