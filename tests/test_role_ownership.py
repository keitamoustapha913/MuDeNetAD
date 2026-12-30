import unittest

import numpy as np
import torch

from normal_parts.role_ownership import fit, outlines, spacing


class RoleOwnershipTest(unittest.TestCase):
    def setUp(self):
        self.centers = np.array([[20.0, 30.0], [81.0, 30.0]])
        self.mask = np.ones((100, 100), bool)

    def test_distance_control_and_chunking(self):
        def distance(delta):
            return -delta.square().sum(-1, keepdim=True)

        old, near, learned = outlines(self.mask, 0, self.centers, distance)
        self.assertTrue(old.all())
        self.assertTrue(near[:, :51].all())
        self.assertFalse(near[:, 51:].any())
        np.testing.assert_array_equal(near, learned)

    def test_model_cannot_expand_or_create_alarms(self):
        net = torch.nn.Linear(2, 1)
        self.mask[:, :25] = False
        for mask in [self.mask, np.zeros_like(self.mask)]:
            for a in outlines(mask, 0, self.centers, net):
                self.assertFalse((a & ~mask).any())

    def test_relabeling_does_not_change_boundaries(self):
        net = torch.nn.Linear(2, 1)
        a = outlines(self.mask, 0, self.centers, net)
        b = outlines(self.mask, 1, self.centers[::-1].copy(), net)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_transfer_seed_and_rng(self):
        points = self.centers + np.random.default_rng(42).normal(size=(30, 2, 2))
        state = torch.get_rng_state()
        a = fit([points], 42, steps=10)
        b = fit([points], 42, steps=10)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(x, y)

    def test_reject_collapsed_centers(self):
        with self.assertRaises(ValueError):
            spacing(np.ones((3, 2)))

    def test_audit_rejects_moved_pixels_and_changed_alarm(self):
        from normal_parts.role_ownership_results import METHODS, audit

        masks = {k: [8, 10, 0.4] for k in METHODS}
        row = {
            "limits": dict.fromkeys(METHODS, 0.5),
            "images": {"logical_anomalies/001": [9, masks]},
        }
        audit(row, {})
        for replacement in ([7, 10, 0.4], [8, 10, 0.6], [9, 9, 0.4]):
            masks["transferred"] = replacement
            with self.assertRaises(ValueError):
                audit(row, {})
