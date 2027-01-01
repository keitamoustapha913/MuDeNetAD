import unittest

import numpy as np
import torch

from moving_damage import Damage, corrupt, measure, project


class TestMovingDamage(unittest.TestCase):
    def test_mask_is_measured_edit(self):
        x = torch.rand(12, 3, 24, 24)
        changed, mask = corrupt(x)
        torch.testing.assert_close(mask, (changed - x).abs().mean(1) > 0.12)

    def test_rotation_average(self):
        net = Damage().eval()
        x = torch.rand(3, 3, 24, 24)
        scores, masks = measure(net, x)
        rotated, outlines = measure(net, x.rot90(1, (-1, -2)))
        np.testing.assert_allclose(scores, rotated, atol=1e-6)
        np.testing.assert_allclose(np.rot90(masks, axes=(2, 1)), outlines, atol=1e-6)

    def test_clipped_crop(self):
        field = np.ones((24, 24), "f")
        out = project(field, (0, 1), (20, 30), 7)
        self.assertEqual(out.sum(), 20)
        self.assertTrue(out[:5, :4].all())

    def test_inventory_evidence(self):
        from moving_damage import decision

        self.assertEqual(decision(5, 2, 3, 1, 10000, 25, 0), "prior")
        self.assertEqual(decision(5, 3, 3, 1, 10000, 25, 0), "damage")
        self.assertEqual(decision(-2, 3, 3, 1, 10000, 25, 500), "flow")
        self.assertEqual(decision(0.5, 3, 3, 1, 0, 25, 0), "prior")

    def test_archive(self):
        from moving_damage_report import corrected, metrics, read, report

        for seed, hits in [(42, 26), (7, 24)]:
            b, c = read(seed)
            revised = corrected(seed, b, c, 4, 69)
            for p, r in b.items():
                if p != "screw_bag":
                    self.assertEqual(r, revised[p])
                for k, v in r.items():
                    if k.startswith("logical"):
                        self.assertEqual(v, revised[p][k])
            result = report(revised)
            self.assertEqual(result["passed"], 10)
            before = metrics(report(b)["products"]["screw_bag"])
            after = metrics(result["products"]["screw_bag"])
            self.assertEqual(after[5], hits)
            for i in [3, 4, 6, 7]:
                self.assertGreater(after[i], before[i])
