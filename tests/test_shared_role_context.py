import unittest

import torch

from normal_parts import shared_role_context as r


class RoleTests(unittest.TestCase):
    def test_motion_preserves_total_but_changes_region(self):
        z = torch.zeros(1, 1024, 16)
        z[0, 0, 2] = 1
        moved = z.roll(512, 1)
        torch.testing.assert_close(r.inventory(z, 1), r.inventory(moved, 1))
        self.assertFalse(torch.equal(r.inventory(z, 4), r.inventory(moved, 4)))
        self.assertFalse(r.quantity(z, moved).any())
        self.assertEqual(r.quantity(z.repeat(2, 1, 1), moved).shape, (2, 1024))

    def test_shortage_and_excess_project_to_different_sites(self):
        p = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
        z = torch.tensor([[[0.0, 0.0], [0.0, 1.0]]])
        torch.testing.assert_close(r.quantity(z, p), torch.full((1, 2), 0.5))

    def test_identity_has_no_direct_vote_on_its_own_reference(self):
        ref = torch.rand(20, 1024, 16)
        z = ref[:1].repeat(2, 1, 1)
        z[1, :, 2] = 0
        for n in (1, 4):
            pred = r.estimates(z, ref, n, None)
            torch.testing.assert_close(pred[0, :, 2], pred[1, :, 2])
