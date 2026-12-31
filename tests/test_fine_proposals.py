import unittest

import numpy as np
import torch

from fine_competition import compare, crop_box
from fine_proposals import RegionRanker, proposals, simulate
from fine_ranking import ranking


class CompetitionTests(unittest.TestCase):
    def test_partial_edges_and_full_reproduction(self):
        rng = np.random.default_rng(42)
        field = rng.normal(size=(90, 100))
        for y, x in [(0, 0), (123, 100), (268, 298)]:
            truth = np.zeros((269, 299), bool)
            truth[y, x] = True
            scores = compare(field, truth, 3)
            self.assertEqual(scores[-1], ranking(field, truth))
            self.assertGreaterEqual(scores[0][0], scores[1][0])
            self.assertGreaterEqual(scores[1][0], scores[2][0])
            box = crop_box(truth, 3)
            self.assertEqual(field[box].shape, (24, 24))
            self.assertTrue(
                all(
                    i.start <= p // 3 < i.stop for i, p in zip(box, [y, x], strict=True)
                )
            )

    def test_multiple_distant_defects_preserved(self):
        truth = np.zeros((251, 201), bool)
        truth[[0, -1], [0, -1]] = True
        self.assertEqual(crop_box(truth, 3), (slice(0, 84), slice(0, 67)))
        with self.assertRaises(ValueError):
            crop_box(~np.ones_like(truth), 3)

    def test_peak_sums_and_empty_output(self):
        field = np.array([[2, 1, -1, 4], [0, -1, -1, 3]], "f")
        rgb = np.zeros((*field.shape, 3), "f")
        ids, x = proposals(field, rgb, rgb, rgb + 1)
        net = RegionRanker.fit(x, [0, 1], 42, steps=2)
        scores = net.scores(x)
        np.testing.assert_array_equal(scores["peak"], [2, 4])
        np.testing.assert_allclose(scores["mass"], [3, 7], rtol=1e-6)
        np.testing.assert_array_equal(np.r_[False, scores["peak"] > 3][ids], field >= 3)
        _, empty = proposals(field * 0, rgb, rgb, rgb + 1)
        self.assertTrue(all(len(v) == 0 for v in net.scores(empty).values()))
        with self.assertRaises(ValueError):
            RegionRanker.fit(x, [0, 0], 7)

    def test_synthetic_changes_are_measured_after_quantization(self):
        x = np.random.default_rng(7).integers(256, size=(5, 32, 28, 3), dtype=np.uint8)
        before = torch.random.get_rng_state()
        y, truth = simulate(x, 42)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        np.testing.assert_array_equal(truth, np.abs(y.astype(int) - x).max(-1) > 10)
        np.testing.assert_array_equal(y, simulate(x, 42)[0])
