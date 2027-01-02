import unittest

import numpy as np
import torch

from normal_parts.shared_regional_tally import (
    closest,
    discrepancy,
    inspect,
    pooled,
    support,
)
from normal_parts.shared_regional_tally_report import recovery


class RegionalTests(unittest.TestCase):
    def test_move_changes_regional_but_preserves_global(self):
        ref = torch.eye(2)[torch.arange(24).repeat_interleave(24) // 12].repeat(
            10, 1, 1
        )
        moved = ref[:1].flip(1)
        torch.testing.assert_close(pooled(ref[:1], 1), pooled(moved, 1))
        x = torch.cat([ref[:5], moved])
        self.assertEqual(inspect(ref, x, "global", n=5)[0].item(), 0)
        self.assertGreater(inspect(ref, x, "shared", n=5)[0].item(), 0)

    def test_independent_can_mix_incompatible_references(self):
        ref = torch.tensor([[[1.0], [1.0]], [[0.0], [0.0]]])
        x = torch.tensor([[[1.0], [0.0]]])
        local = closest(ref, x, 1)
        whole = closest(ref.mean(1, keepdim=True), x.mean(1, keepdim=True), 1)
        self.assertFalse(discrepancy(ref, x, local).any())
        self.assertTrue(discrepancy(ref, x, whole.expand(-1, 2, -1)).any())

    def test_support_follows_expected_site_when_missing(self):
        ref = torch.eye(2)[torch.tensor([0, 1, 1, 1])].repeat(3, 1, 1)
        q = torch.tensor([[[0.0, 1.0]] * 4])
        area = torch.ones(1, 2, 2, dtype=torch.bool)
        m = support(ref, q, area)
        self.assertGreater(m[0, 0, 0], m[0, 1, 1])
        area[:, 1] = False
        self.assertFalse(support(ref, q, area)[:, 1].any())

    def test_other_queries_do_not_change_scores(self):
        x = torch.rand(30, 576, 4, generator=torch.Generator().manual_seed(7))
        for mode in ("global", "independent", "shared"):
            a = inspect(x[:10], x[10:21], mode, 10)
            b = inspect(x[:10], x[10:], mode, 10)
            for one, many in zip(a, b):
                torch.testing.assert_close(one, many[:1])

    def test_recovery_excludes_previous_alerts(self):
        mask = torch.ones(4, 2, 2, dtype=torch.bool)
        mask[1, :, 0] = False
        actual = np.zeros((4, 2, 2), int)
        actual[:3, 0, 0] = 4
        labels = np.array(["logical_anomalies"] * 3 + ["good"])
        self.assertEqual(
            recovery(mask, np.array([False, True, True, True]), actual, labels),
            [2, 2, 1, 8, 4, 1],
        )
