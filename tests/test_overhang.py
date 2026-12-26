import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from normal_parts.overhang import Overhang, OverhangInspector, features
from normal_parts.overhang_results import compare


class TestOverhang(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 80, 3), np.uint8)
        cv.circle(self.image, (40, 40), 16, (0, 0, 255), -1)
        self.model = Overhang(
            np.zeros((80, 80), "f"),
            np.zeros((1, 9)),
            {"area": 10, "distance": [1, 2, 3, 4]},
        )

    def test_normal_spill_avoids_search(self):
        self.model.limits["area"] = self.model.spill(self.image)[0]
        with patch("normal_parts.overhang.circles") as search:
            self.assertEqual(self.model.masks(self.image), {})
            search.assert_not_called()

    @patch("normal_parts.overhang.circles", return_value=[(1, 1, 7), (40, 40, 16)])
    def test_familiar_object_preserves_inventory(self, search):
        self.model.bank[0] = features(self.image, 40, 40, 16)
        prior = Mock()
        inspector = OverhangInspector(prior, self.model)
        self.assertIs(inspector.predict(self.image), prior.predict.return_value)
        self.model.bank[:] = 0
        np.testing.assert_array_equal(
            inspector.predict(self.image), self.image[:, :, 2] > 0
        )

    def test_empty_bank(self):
        empty = np.zeros((8, 80, 80, 3), np.uint8)
        self.assertIsNone(Overhang.learn(empty, empty))

    def test_nested_controls(self):
        prior = {"test": [10, 0, 0]}
        record = {
            "limits": self.model.limits,
            "images": {"test": [10, {"shape": [8, 9], "q90": [8, 9]}]},
        }
        rows = compare(prior, record)
        self.assertEqual(rows["q95"], prior)
        self.assertEqual(rows["q90"]["test"], [10, 8, 9])
        record["images"]["test"][1]["q99"] = [8, 9]
        with self.assertRaises(ValueError):
            compare(prior, record)
