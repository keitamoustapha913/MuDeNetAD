import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.multi_vacancy import assign, complete, encode, fit
from normal_parts.multi_vacancy_results import combine, metrics


class MultiVacancyTest(unittest.TestCase):
    def test_mask_hides_values(self):
        points = torch.ones(1, 3, 2)
        visible = torch.tensor([[False, True, False]])
        out = encode(points, visible)
        points[:, ::2] = 500
        torch.testing.assert_close(out, encode(points, visible))

    def test_unordered_assignment_and_empty_layout(self):
        centers = np.array([[20, 0], [10, 0], [0, 0], [30, 0]], float)
        a = np.array([[31, 1], [9, 0]])
        p, m = assign(a, centers)
        np.testing.assert_array_equal(m, [False, True, False, True])
        np.testing.assert_array_equal(p, assign(a[::-1], centers)[0])
        x, missing = complete(SimpleNamespace(centers=centers), None, a[:0])
        np.testing.assert_array_equal(x, centers)
        self.assertTrue(missing.all())

    def test_hidden_positions_follow_shared_motion(self):
        memory = SimpleNamespace(
            centers=np.array([[0, 0], [20, 0], [40, 0]], float),
            scale=np.ones((3, 2)),
            layouts=np.random.default_rng(42).normal(size=(200, 1, 2)).repeat(3, 1),
        )
        state = torch.get_rng_state()
        net = fit(memory, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        xy, missing = complete(memory, net, np.array([[21.0, 1.0]]))
        np.testing.assert_allclose(xy, memory.centers + 1, atol=0.25)
        np.testing.assert_array_equal(missing, [True, False, True])

    def test_abstentions_and_healthy_alarms_count(self):
        truth = {"logical/1": 5, "logical/2": 5, "logical/3": 5, "good/1": 0}
        single = {"logical/1": (5, 5, 5), "good/1": (0, 0, 5)}
        multiple = {"logical/2": (2, 5, [[5, 5]] * 3)}
        records = combine(truth, single, multiple)
        self.assertEqual(metrics(records, "logical", 0)["overlap"], 1)
        result = metrics(records, "logical", 3)
        self.assertEqual(result["overlap"], 2)
        self.assertEqual(result["healthy_alarms"], 1)
        self.assertAlmostEqual(result["mean"], 200 / 3)
        self.assertAlmostEqual(result["pooled"], 200 / 3)

    def test_disjoint_candidates_and_mask_counts(self):
        truth = {"x": 3}
        row = {"x": (3, 2, 2)}
        with self.assertRaises(ValueError):
            combine(truth, row, {"x": (2, 3, [[0, 0]] * 3)})
        with self.assertRaises(ValueError):
            combine(truth, {}, {"x": (2, 3, [[3, 1]] * 3)})
