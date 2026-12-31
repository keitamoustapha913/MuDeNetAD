import unittest

import numpy as np
import torch

from normal_parts.endpoint_direction import correlation, fit, joint, rank
from normal_parts.endpoint_direction_results import compare


class TestEndpointDirection(unittest.TestCase):
    def test_correlation_handles_light_and_blank_views(self):
        ref = np.arange(1020, dtype="f").reshape(17, 60) % 100
        x = np.stack([ref + 40, 150 - ref, np.zeros_like(ref)])
        np.testing.assert_allclose(correlation(x, ref, 1), [1, -1, 0], atol=1e-5)

    def test_joint_alignment_keeps_distinct_centers(self):
        sizes = np.array([100.0, 150.0])

        def item(x, s):
            return (
                np.array([[i, 0] for i in x]),
                np.tile([1, 0], (len(x), 1)),
                [np.array(s)],
            )

        a = item([0, 50], [1, 0.9])
        b = item([2, 45], [0.98, 0.6])
        pair = joint([a, b], sizes, 0, 0)
        self.assertEqual(sorted(q[1][0] for q in pair), [2, 50])
        self.assertIsNone(joint([a], sizes, 0, 0))
        self.assertIsNone(joint([a, item([0], [-np.inf])], sizes, 0, 0))

    def test_network_checks_opposite_end(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        x = torch.full((8, 1, 17, 18), -1.0)
        x[::2, :, 4:13, 4:11] = 1
        y = torch.tensor([1.0, 0.0] * 4)
        state = torch.get_rng_state()
        net = fit(x, y, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        p = np.zeros((3, 17, 60), "B")
        p[:2, 4:13, 4:11] = 255
        p[1:, 4:13, 30:37] = 255
        front, both = rank(p, np.zeros(3), 1, net)
        self.assertAlmostEqual(front[0], front[1])
        self.assertGreater(both[0], both[1])
        self.assertGreater(both[1], both[2])

    def test_only_selected_length_masks_change(self):
        base = {"a": (10, [[5, 7]]), "b": (10, [[4, 8]]), "c": (0, [[0, 0]])}
        row = [10, [None, [6, 9], [7, 10]]]
        record = {"42": {"a": row, "b": row, "c": [0, [[0, 5]] * 3]}}
        rows = compare(base, record, 42, {"a"})
        self.assertEqual(rows["a"][1], [[5, 7], [5, 7], [6, 9], [7, 10]])
        self.assertEqual(rows["b"][1], [[4, 8]] * 4)
        self.assertEqual(rows["c"][1], [[0, 0]] * 4)
        with self.assertRaises(ValueError):
            compare(base, record, 42, {"c"})
        for bad in [[9, [None] * 3], [10, [[2, 1]] * 3], [10, [None]]]:
            record["42"]["a"] = bad
            with self.assertRaises(ValueError):
                compare(base, record, 42, {"a"})
