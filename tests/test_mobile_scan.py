import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.mobile_scan import distances, response, stable
from normal_parts.mobile_scan_results import summary


class TestMobileScan(unittest.TestCase):
    def test_scale_and_sampling(self):
        image = torch.zeros(1, 1, 7, 9)
        points = np.array([[[5, 9], [13, 1]]])
        d = distances(image, points, 2, 2)
        self.assertEqual(d.shape, (1, 4, 5))
        self.assertEqual(d[0, 2, 1], 0)
        self.assertEqual(d[0, 0, 3], 0)
        self.assertEqual(d[0, 1, 1], 4)

    def test_no_empty_density(self):
        values = np.array([[0, 40, 9], [0, 38, 10], [0, 42, 11]])
        self.assertEqual(stable(values), 1)

    def test_rotated_rank(self):
        im = np.zeros((2, 110, 160, 3), np.uint8)
        im[:, 20:25, 20:25] = 255
        im[0, 80:85, 120:125] = 200
        values = response(torch.nn.Identity(), im, 2)
        np.testing.assert_allclose(values[:, 0], values[:, 1])
        self.assertGreater(values[0, 1], values[1, 1])

    def test_counts(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "normal_parts_mobile_scan_results.json"
        )
        records = json.loads(path.read_text())
        for record in records["screw_bag"].values():
            rows = record["images"]
            self.assertEqual(len(rows), 341)
            for row in rows.values():
                if row["mobile"][1]:
                    self.assertEqual(row["mobile"], row["rotated"])
            results = summary(record)
            self.assertEqual(results["mobile"]["clean"], 0)
            self.assertLess(
                results["mobile"]["structural_pixels"],
                results["rotated"]["structural_pixels"],
            )
            self.assertGreater(results["mobile"]["overlap"], 0)
