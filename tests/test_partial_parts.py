import unittest

import numpy as np
import torch

from normal_parts.partial_arc import masks, polar
from normal_parts.partial_arc_check import position
from normal_parts.partial_parts import complete, fit, targets


class PartialTest(unittest.TestCase):
    def test_inventory_includes_type_and_spare(self):
        row = np.array([[4, 0], [3, 0], [2, 1], [1, 1], [0, 1]])
        self.assertTrue(complete(row, 2, 0))
        self.assertFalse(complete(row, 2, -1))
        self.assertFalse(complete(row, 2, 1))
        self.assertFalse(complete(row, 3, 0))

    def test_discovered_coordinates_round_trip(self):
        points = np.array([[100.5, 120.5], [210.5, 89.5]])
        r = 20
        row = np.zeros((3, 4))
        row[:2, 2:] = (points + 0.5) * 4 / r - 0.5
        np.testing.assert_allclose(position(row, r), points)

    def test_separate_fields(self):
        _, out = targets(
            (20, 35), torch.tensor([[[7.0, 9.0], [21.0, 6.0]]]), torch.tensor([[0, 1]])
        )
        self.assertEqual(out.shape, (1, 2, 20, 35))
        self.assertEqual(float(out[0, 0, 9, 7]), 1.0)
        self.assertEqual(float(out[0, 1, 6, 21]), 1.0)
        self.assertLess(float(out[0, 1, 9, 7]), 0.01)

    def test_arc_wraps_across_horizontal(self):
        signals = np.zeros(80)
        signals[[-1, 0, 1]] = 1
        disk, arc = masks((70, 70), [35.0, 35.0], 20, signals)
        self.assertTrue(arc[34, 54] and arc[36, 54])
        self.assertFalse(arc[35, 15])
        self.assertFalse((arc & ~disk).any())
        image = np.zeros((70, 70, 3), "uint8")
        image[35, 36:] = 255
        profile = polar(image, np.array([[35.0, 35.0]]), 20)
        self.assertGreater(profile[0, :, 0].mean(), 0.95)
        self.assertEqual(profile[0, :, 40].mean(), 0)

    def test_control_initialization_and_reproducibility(self):
        rng = np.random.default_rng(42)
        images = rng.random((8, 24, 24, 3), dtype="f")
        xy = np.tile([[6, 7], [18, 17]], (8, 1, 1))
        labels = np.tile([0, 1], (8, 1))

        def weights(hide, steps):
            net = fit(images, xy, labels, 42, hide, steps=steps)
            return torch.cat([v.flatten().detach() for v in net.parameters()])

        self.assertTrue(torch.equal(weights(True, 0), weights(False, 0)))
        self.assertTrue(torch.equal(weights(True, 2), weights(True, 2)))
        self.assertFalse(torch.equal(weights(True, 2), weights(False, 2)))

    def test_round_review_preserves_long_part_evidence(self):
        from normal_parts.partial_joint import apply

        row = np.array([[4, 0], [3, 0], [2, 1], [1, 1], [0, 1]])
        original = [10, 4, 50]
        region = [10, 10, 500]
        disk = [10, 6, 20]
        args = (row, 2, 0, 0.7, 0.5, disk)
        self.assertEqual(apply(original, region, False, False, *args), original)
        self.assertEqual(apply(original, region, True, True, *args), region)
        self.assertEqual(apply(original, region, False, True, *args), disk)
        self.assertEqual(
            apply(original, region, False, True, row, 2, 0, 0.2, 0.5, disk), [10, 0, 0]
        )

    def test_pairing_uses_scores_only(self):
        from normal_parts.partial_joint import paired

        a = {"validation": [1, 4], "details": {"one": [3, [99, 0, 55]]}}
        b = {"validation": [5, 2], "test": {"one": 7}}
        val, values = paired(a, b)
        np.testing.assert_array_equal(val, [3, 3])
        self.assertEqual(values, {"one": 5})
        with self.assertRaises(ValueError):
            paired(a, {"validation": [1, 2], "test": {}})

    def test_complete_replay(self):
        from normal_parts.extent_mass_results import read
        from normal_parts.logical_scan_results import summarize
        from normal_parts.partial_joint import audit

        saved = read("partial_parts")
        for run in saved.values():
            self.assertEqual(len(run["test"]), 341)
            self.assertEqual(len(run["validation"]), 60)
        expected = {"42": (83.53, 81.79, 70, 6), "7": (83.50, 82.45, 69, 9)}
        found = {}
        for seed, hide, method, rows in audit():
            self.assertEqual(len(rows), 341)
            if method == "average" and hide == "False":
                report = summarize(rows)
                found[seed] = (
                    round(report["logical_anomalies"]["dice"], 2),
                    round(report["combined"]["dice"], 2),
                    report["structural_anomalies"]["misses"],
                    report["clean"],
                )
        self.assertEqual(found, expected)
