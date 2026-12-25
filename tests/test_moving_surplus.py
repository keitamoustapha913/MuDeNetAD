import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.mobile_scan import response
from normal_parts.mobile_scan_results import summary
from normal_parts.moving_surplus import Surplus, select, standardize


class TestMovingSurplus(unittest.TestCase):
    def test_select_agrees_with_measured_size(self):
        scores = np.array([[[0.8, 0.3], [0.4, 0.7]], [[0.9, 0.2], [0.8, 0.4]]])
        measured = np.array([[7, 20], [20, 10]])
        lengths = np.array([10, 20])
        np.testing.assert_array_equal(select(scores, measured, lengths, 1), [1, 1])
        measured[0, 1] = 15
        self.assertIsNone(select(scores, measured, lengths, 1))

    def test_constant_contrast(self):
        self.assertFalse(standardize(np.ones((4, 9, 10))).any())

    def test_rotation_proposals(self):
        im = np.zeros((2, 110, 160, 3), np.uint8)
        im[:, 20:25, 20:25] = 255
        im[:, 80:85, 120:125] = 200
        im[:, 80:85, 30:35] = 155
        original = response(torch.nn.Identity(), im, 2)
        values, points = response(torch.nn.Identity(), im, 2, proposals=True)
        np.testing.assert_allclose(values, original)
        np.testing.assert_allclose(
            points[0, :, :2], [[22.5, 22.5], [122.5, 82.5], [32.5, 82.5]]
        )
        model = Surplus(None, None, None, points[0, -1, 2])
        self.assertEqual(model.predict(None, points[0], None), {})

    def test_archive(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "normal_parts_mobile_scan_results.json"
        )
        records = json.loads(path.read_text())
        for record in records["screw_bag"].values():
            scores = summary(record)
            for item in record["images"].values():
                if item["extended"][1]:
                    self.assertEqual(item["extended"], item["ranked"])
                self.assertIn(item["ranked"], (item["allow_overlap"], item["length"]))
            self.assertGreater(scores["ranked"]["mean"], scores["length"]["mean"])
            self.assertGreater(
                scores["ranked"]["small"]["dice"], scores["length"]["small"]["dice"]
            )
            self.assertEqual(scores["ranked"]["clean"], scores["length"]["clean"])
