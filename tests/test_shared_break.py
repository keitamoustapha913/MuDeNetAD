import unittest

import numpy as np
import torch

from normal_parts.shared_break import damage, restore


class TestBreak(unittest.TestCase):
    def test_edits_are_confined_to_visible_material(self):
        x = torch.zeros(24, 3, 32, 32)
        x[:, 0, 8:24, 10:22] = 1
        altered, target = damage(x, torch.zeros_like(x[0]), 0.3)
        self.assertTrue(target.any())
        self.assertFalse(target[:8].any())
        self.assertFalse(target[:, :, :10].any())
        self.assertFalse(altered[:, 0][target].any())
        torch.testing.assert_close(x[:8], altered[:8])

    def test_restored_outline_inside_cell(self):
        im = np.zeros((100, 160, 3), "B")
        mask = restore(im, (5, 10, 35, 40), np.ones((32, 32), "f"))
        self.assertEqual(mask.sum(), 52 * 52)
        self.assertTrue(mask[24:76, 14:66].all())

    def test_selection(self):
        from normal_parts.shared_cell_detail import choose

        self.assertEqual(choose({"decode": 200, "rare": 300}, 12000), "decode")
        self.assertIsNone(choose({"rare": 30}, 18000))
        self.assertEqual(choose({"rare": 130, "strict": 240}, 0), "strict")
        self.assertEqual(choose({"rare": 50, "strict": 240}, 0), "rare")

    def test_all_photos_at_two_seeds(self):
        from normal_parts.shared_cell_detail_report import (
            metrics,
            read,
            report,
            selected,
        )

        for seed in (42, 7):
            data = read(seed)
            base, p, _ = data
            new = selected(seed, data)
            for product, rows in base.items():
                for k, v in rows.items():
                    if product != p or not k.startswith("structural"):
                        self.assertEqual(new[product][k], v)
            stats = report(new)
            r = metrics(stats["products"][p])
            self.assertEqual((stats["passed"], r[2], r[5], r[-1]), (11, 91, 50, 0))
            self.assertGreater(r[3], 60)
            self.assertGreaterEqual(r[4], 47)
