import unittest

import numpy as np
import torch

from normal_parts import site_edit_transfer as transfer
from normal_parts import site_set_edit as edits


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).random((12, 4, 1), dtype=np.float32)
        self.net = transfer.fit(self.x, 7, steps=3)
        self.ref = self.x[:, :3]
        self.active = np.ones((12, 4), bool)
        self.active[:, 2] = False

    def test_new_reference_only_changes_buffer(self):
        weights = [p.detach().clone() for p in self.net.parameters()]
        center = self.net.center.clone()
        self.net.calibrate(self.ref)
        self.assertFalse(torch.equal(center, self.net.center))
        for p, q in zip(weights, self.net.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
        t = torch.from_numpy(self.x)
        mask = torch.from_numpy(self.active)
        for a, b in zip(
            self.net(t, mask),
            self.net(t, mask, torch.from_numpy(self.ref)),
            strict=True,
        ):
            torch.testing.assert_close(a, b)

    def test_binary_names_and_order_do_not_matter(self):
        a = transfer.BothOrders(self.net, self.ref)
        b = transfer.BothOrders(self.net, 1 - self.ref)
        y, p = edits.infer(a, self.x, self.active)
        order = [2, 3, 0, 1]
        other = 1 - self.x[:, order]
        other[:, 0] = 100
        z, q = edits.infer(b, other, self.active[:, order])
        np.testing.assert_allclose(z, y, atol=1e-6)
        np.testing.assert_allclose(q, p[:, order], atol=1e-6)
        self.assertTrue(np.isneginf(q[:, 0]).all())

    def test_only_equal_size_decisions_can_change(self):
        val = (None, self.x, self.active)
        active = self.active.copy()
        active[0] = True
        active[1] = False
        groups = [val, val, (None, self.x, active)]
        decisions, _ = transfer.compare(self.x, groups, 3, 7, steps=2)
        for labels in decisions.values():
            self.assertEqual(list(labels[:2]), [2, 1])
            self.assertTrue(set(labels[2:]) <= {0, 3})
        self.assertFalse(decisions["count"][2:].any())

    def test_reproducible_control(self):
        one, two = [transfer.fit(self.x, 7, shuffle=True, steps=3) for _ in range(2)]
        for p, q in zip(one.parameters(), two.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
        self.assertTrue(
            any(
                not torch.equal(p, q)
                for p, q in zip(one.parameters(), self.net.parameters(), strict=True)
            )
        )


class TransferRouteTests(unittest.TestCase):
    def test_only_unique_sources_and_unclaimed_destinations(self):
        from unittest.mock import patch

        from normal_parts import site_edit_transfer_check as check

        with (
            patch.object(check, "prepare") as prepare,
            patch.object(check, "score") as score,
        ):
            sources = {42: ["source"], 7: ["one", "two"]}
            saved = {42: {"bounded": ["prior"]}}
            result = check.extend("unused", saved, sources)
            prepare.assert_not_called()
            self.assertEqual(result, {42: {key: ["prior"] for key in check.METHODS}})
            prepare.return_value = None
            self.assertEqual(check.extend("unused", {}, sources), {})
            prepare.assert_called_once_with("unused", 42, regional_only=True)
            score.assert_not_called()

    def test_pass_only_selected_source_to_scorer(self):
        from pathlib import Path
        from unittest.mock import patch

        from normal_parts import site_edit_transfer_check as check

        with (
            patch.object(check, "prepare", return_value=("target", 3, "context")),
            patch.object(
                check, "score", return_value={"symmetric": [(False, True, 2, 2, 1)]}
            ) as score,
        ):
            root = Path("example")
            result = check.extend(root, {}, {7: ["train"]})
            score.assert_called_once_with(root, 7, "train", "target", 3, "context")
            self.assertEqual(result[7], score.return_value)
