import itertools
import unittest

import numpy as np
import torch

from normal_parts.compatibility import Compatibility
from normal_parts.compatibility_check import evaluate


class CompatibilityTests(unittest.TestCase):
    def test_role_specific_codes_and_irrelevant_context(self):
        rows = np.array(
            [
                [i, (i + 1) % 3, 2 - i, noise]
                for i, noise in itertools.product(range(3), repeat=2)
            ]
            * 50
        )
        grid = np.array(list(itertools.product(range(3), repeat=3)))
        for seed in [42, 7]:
            state = torch.get_rng_state()
            model = Compatibility.learn(rows, seed)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertEqual(len(model.tables), 6)
            cases = np.column_stack((grid, np.zeros(len(grid), int)))
            expected = (grid[:, 1] == (grid[:, 0] + 1) % 3) & (
                grid[:, 2] == 2 - grid[:, 0]
            )
            np.testing.assert_array_equal(model.accepts(cases), expected)
            self.assertEqual(model.expected([2, 1, 2, 0], 0), {0})
            self.assertEqual(model.expected([2, 1, 2, 0], 3), set())

    def test_learn_different_rules_with_identical_inputs_at_inference(self):
        grid = np.array(list(itertools.product(range(2), repeat=2)))
        for normal in ([[0, 0], [1, 1]], [[0, 1], [1, 0]]):
            model = Compatibility.learn(np.array(normal * 60), 42, exchangeable=True)
            np.testing.assert_array_equal(
                model.accepts(grid), [list(r) in normal for r in grid]
            )

    def test_abstain_without_predictive_evidence(self):
        for rows in (
            [[0, 0]] * 100,
            [[0, 1]] * 100,
            list(itertools.product(range(2), repeat=2)) * 100,
            [[1, 1]] * 99 + [[0, 0]],
        ):
            self.assertIsNone(Compatibility.learn(rows, 42))
        self.assertIsNone(Compatibility.learn([[0, 1]], 7, exchangeable=True))

    def test_unknown_codes_cannot_wrap_to_a_known_class(self):
        model = Compatibility({(0, 1): np.array([0, 1, -1])}, 2)
        for row in ([-2, 1], [3, 0], [2, -1]):
            self.assertFalse(model.accepts(row))
            self.assertEqual(model.expected(row, 1), set())

    def test_independent_local_cluster_numbering(self):
        for perm in itertools.permutations(range(3)):
            held = np.array([[i, i, perm[i]] for i in range(3)] * 20)
            model = Compatibility.learn(np.tile(held, (6, 1)), 7)
            result = evaluate(model, held, 3)
            self.assertEqual(result["learned"]["normal_accepted"], 60)
            self.assertEqual(result["learned"]["substitutions_rejected"], 120)
            self.assertEqual(
                result["numeric_equality"]["normal_accepted"],
                20 * sum(i == j for i, j in enumerate(perm)),
            )
