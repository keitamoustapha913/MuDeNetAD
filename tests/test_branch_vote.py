import unittest

import numpy as np

from normal_parts.branch_results import histogram, recount
from normal_parts.branch_vote import combine
from normal_parts.independent_results import joint
from normal_parts.warning_cache import score


class BranchTest(unittest.TestCase):
    def test_overlap_preserves_original(self):
        masks = np.zeros((6, 7, 9), bool)
        masks[:, 2, 2] = True
        proposed = np.zeros_like(masks)
        proposed[1, 2, 2:4] = True
        np.testing.assert_array_equal(combine(masks, proposed), masks[0])
        proposed[1, 2, 2] = False
        np.testing.assert_array_equal(combine(masks, proposed, 1), proposed[1])
        np.testing.assert_array_equal(combine(masks, proposed, 2), masks[0])

    def test_joint_decisions(self):
        rng = np.random.default_rng(42)
        groups = np.array([rng.choice(12, 6, replace=False) for _ in range(10)])
        masks = rng.random((12, 8, 7)) < 0.4
        proposals = rng.random(masks.shape) < 0.6
        masks[:, 4:] = False
        proposals[:, :4] = False
        truth = rng.random((8, 7)) < 0.5
        item = joint(masks, truth)
        record = histogram(masks, proposals, truth)
        for n in (1, 2, 3, None):
            direct = [score(combine(masks[g], proposals[g], n), truth) for g in groups]
            np.testing.assert_array_equal(recount(item, record, groups, n), direct)
        record[1][0] += 1
        with self.assertRaises(ValueError):
            recount(item, record, groups, 1)
