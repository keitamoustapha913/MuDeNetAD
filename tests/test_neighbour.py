import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.neighbour import choose, collisions, predict, unsupported_spare
from normal_parts.neighbour_results import replay


class NeighbourTests(unittest.TestCase):
    def test_only_the_forward_axis_can_cross_a_neighbour(self):
        points = np.array([[0, 0], [4, 0]])
        grid = np.zeros((2, 2, 1, 3, 2))
        grid[:, :, :, :, 0] = (
            points[:, None, None, None, 0]
            + np.array([[-4, 0, 4], [4, 0, -4]])[:, None, :]
        )
        hit = collisions(grid, points, 1)
        np.testing.assert_array_equal(hit, [[True, False], [False, True]])
        self.assertTrue(collisions(grid, points, 1, False).all())
        np.testing.assert_array_equal(
            collisions(grid[..., ::-1], points[:, ::-1], 1), hit
        )

    def test_protect_larger_existing_warning(self):
        self.assertIsNone(choose(100, {"full": 50, "overrun": 130, "spare": 130}))
        self.assertEqual(choose(100, {"full": 101}), "full")
        self.assertEqual(choose(0, {"overrun": 20}), "overrun")
        self.assertEqual(choose(0, {"spare": 20}), "spare")

    def test_reject_spare_only_with_independent_evidence(self):
        row = np.array([[2, 2, 5], [1, 1, 4], [8, 8, 2]])
        model = SimpleNamespace(weakest=2, spare=1, length=SimpleNamespace(limit=20))
        model.measure = lambda im: ([1, 1, 2, [], 1, 0], {"aligned": 123})
        model.length.observe = lambda im, r: (None, None, 25)
        self.assertIsNone(unsupported_spare(model, None, row))
        model.length.observe = lambda im, r: (None, None, 12)
        self.assertEqual(unsupported_spare(model, None, row), 123)
        model.measure = lambda im: ([1, 1, 2, [], 1, 1], {"aligned": 123})
        self.assertIsNone(unsupported_spare(model, None, row))

    def test_predict_overrun_only_on_empty_prior(self):
        prior = np.zeros((5, 5), bool)
        model = SimpleNamespace(detector=None)
        with (
            patch("normal_parts.neighbour.locate"),
            patch("normal_parts.neighbour.propose", return_value=None),
            patch("normal_parts.neighbour.overrun", return_value=~prior) as fn,
        ):
            self.assertTrue(predict(model, None, prior).all())
            prior[0, 0] = True
            self.assertIs(predict(model, None, prior), prior)
            fn.assert_called_once()

    def test_replay_checks_evidence_and_targets(self):
        rows = {"a": {"k": [20, 0, 0]}}
        data = {"a": {"images": {"k": [20, {"overrun": [14, 16]}]}, "evidence": [2]}}
        ref = {"a": {"images": {"k": [20]}, "evidence": [2]}}
        self.assertEqual(replay(rows, data, ref)["a"]["k"], [20, 14, 16])
        ref["a"]["images"]["k"][0] = 21
        with self.assertRaises(ValueError):
            replay(rows, data, ref)
        ref["a"]["evidence"] = [3]
        with self.assertRaises(ValueError):
            replay(rows, data, ref)
