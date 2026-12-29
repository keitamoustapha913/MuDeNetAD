import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_joint_completion as completion


class JointCompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = completion.fit([[30, 60]] * 10, 80, 42)

    def test_both_assignments_possible(self):
        np.testing.assert_array_equal(
            completion.complete(self.net, [20, 20], 80), [60, 60]
        )

    def test_visible_long_member_constrains_other(self):
        for pair in ([20, 55], [55, 20]):
            ends = completion.complete(self.net, pair, 80)
            np.testing.assert_array_equal(ends, np.where(np.array(pair) > 30, 60, 30))

    def test_retraining_is_reproducible_and_preserves_rng(self):
        state = torch.get_rng_state()
        repeat = completion.fit([[60, 30]] * 10, 80, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(
            completion.complete(repeat, [20, 55], 80), [30, 60]
        )

    def test_reliable_keeps_both_orders_without_sorting(self):
        pairs = [[30, 60], [59, 29], [30, 30], [9, 60]]
        kept = completion.reliable(pairs, ([30, 60], 2, 0))
        np.testing.assert_array_equal(kept, pairs[:2])

    def test_shuffling_removes_partner_information(self):
        errors = completion.partner_audit([[30, 60]] * 60, 80, 42)
        self.assertLess(errors["paired"], errors["shuffled"])

    def test_skip_intact_and_uncertain_pairs(self):
        twin = SimpleNamespace(
            span=SimpleNamespace(limits=([30, 60], 5, 1), dense=None)
        )
        with patch.object(completion.extent_dense, "observe") as observe:
            for scores, ends in [
                ([1, 1, 0], [20, 30]),
                ([1, 1, 2], [20, 20]),
                ([1, -1, 0], [20, 20]),
            ]:
                observe.return_value = scores, ends, None
                self.assertEqual(completion.review(twin, self.net, None), {})

    def test_no_inventory_keeps_all_methods_unchanged(self):
        row = (False, True, 100, 100, 90)
        result = completion.extend(None, {42: {"surface_mark": [row]}}, {})
        for key in completion.METHODS:
            self.assertEqual(result[42][key], [row])
