import json
import unittest
from pathlib import Path

import numpy as np

from normal_parts.mobile_scan_results import summary
from normal_parts.moving_length import MovingLength, align, box, extent, prepare


class TestMovingLength(unittest.TestCase):
    def test_difference_localization(self):
        views = np.zeros((4, 2, 49, 106), np.uint8)
        labels = np.tile([0, 1], (4, 1))
        views[:, 1, 14:34, 42:79] = 180
        views[0, 1, :, 0] = 255
        self.assertEqual(box(views, labels), (42, 14, 37, 20))
        self.assertIsNone(extent(np.zeros(42)))
        self.assertIsNone(box(np.zeros_like(views), labels))

    def test_invariant_signal_is_removed(self):
        x = np.ones((4, 12, 5, 7), np.float32) * 60
        self.assertFalse(prepare(x).any())
        for i in range(len(x)):
            x[i, i, 1:4, 3:6] += 100
        z = prepare(x)
        t = align(z, z[0, 0])
        score = np.einsum("ijkl,kl->ij", z, t)
        np.testing.assert_array_equal(score.argmax(1), np.arange(4))
        np.testing.assert_allclose(t, t[::-1])

    def test_non_pair_abstains(self):
        self.assertIsNone(
            MovingLength.learn(None, None, {"train": np.zeros((16, 4, 3))}, 42)
        )

    def test_archive(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "normal_parts_mobile_scan_results.json"
        )
        records = json.loads(path.read_text())
        for record in records["screw_bag"].values():
            stats = record["lengths"]
            self.assertGreater(stats["val"] / 60, stats["shuffled"])
            self.assertGreater(np.ptp(stats["typical"]), 2 * stats["tolerance"])
            for row in record["images"].values():
                if row["extended"][1]:
                    self.assertEqual(row["length"], row["extended"])
                self.assertEqual(row["length"][1] > 0, row["raw_axis"][1] > 0)
                if row["individual"][1]:
                    self.assertEqual(row["individual"], row["supported"])
            results = summary(record)
            self.assertGreater(
                results["supported"]["mean"], results["individual"]["mean"]
            )
            self.assertGreater(
                results["length"]["small"]["dice"], results["extended"]["small"]["dice"]
            )
            self.assertGreater(results["length"]["mean"], results["raw_axis"]["mean"])
