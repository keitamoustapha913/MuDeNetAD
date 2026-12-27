import unittest

import numpy as np

from normal_parts.site_fill import conflicts, decide, fit, infer, locate


class FillTest(unittest.TestCase):
    def test_selects_repeatable_edge_after_rotation(self):
        x = np.zeros((10, 64, 64), "f")
        for i, im in enumerate(x):
            im[11 : 45 + i, 5 + i : 42 + i] = 1
        x[-1, :15] = 0
        for direction in range(4):
            std, rot, edge = locate(np.rot90(x, direction, (1, 2)), 9)
            self.assertEqual(std, 0)
            self.assertEqual((rot + direction) % 4, 0)
            self.assertEqual(edge[-1], 15)

    def test_no_boundary(self):
        self.assertIsNone(locate(np.zeros((8, 32, 32)), 4))

    def test_overfill_needs_matching_material(self):
        entry = ([-3, -2, 2, 0], [False] * 4, [0, 0, 10, 2], [0.4, 0.95, 0.1, 0.8])
        scores = {"42": entry, "7": entry}
        self.assertEqual(decide(scores, False).tolist(), [False, True, True, False])
        scores["7"] = (entry[0], entry[1], [0, 2, 10, 2], entry[3])
        self.assertFalse(decide(scores, True).any())

    def test_variant_conflict_needs_familiar_detail(self):
        v = np.array(
            [
                [0.7, 0.85, 0, 1, 1],
                [0.6, 0.8, 1, 0, 0],
                [0.7, 0.9, 1, 0, 1],
                [0.7, 0.3, 1, 0, 1],
                [0.7, 0.9, 8, 1, 0],
            ]
        )
        self.assertEqual(conflicts(v, 2).tolist(), [True, False, False])

    def test_color_model_learns_shared_background(self):
        x = np.zeros((20, 16, 16, 3), "uint8")
        x[::2, 4:12, 4:12, 0] = 255
        x[1::2, 4:12, 4:12, 1] = 255
        labels = np.arange(len(x)) % 2
        model = fit(x, labels, x.std(0).mean(-1), 42)
        p = infer(model, x[:2])
        self.assertLess(p[0, 0, 0].sum(), 0.1)
        self.assertGreater(p[0, 6, 6, 0], 0.9)
        self.assertGreater(p[1, 6, 6, 1], 0.9)

    def test_partial_change_uses_validation_group_mapping(self):
        from normal_parts.site_fill import refine

        p = np.zeros((4, 12, 10, 2))
        p[0, :, :, 1] = 1
        p[1, :, :, 0] = 1
        p[2, :5, :, 0] = 1
        p[2, 5:, :, 1] = 1
        p[3, :, :, 0] = 1
        masks = np.ones((2, 12, 10), bool)
        evidence = np.array(
            [[0, 1, 0, 0, 0], [0, 1, 0, 1, 1], [0, 1, 0, 1, 0], [0, 1, 0, 1, 0]]
        )
        out = refine(p, masks, 2, [0, 0], 0, evidence)
        self.assertTrue(out[0, :5].all())
        self.assertFalse(out[0, 5:].any())
        self.assertTrue(out[1].all())

    def test_unreliable_class_assignment_abstains(self):
        from normal_parts.site_fill import refine

        p = np.zeros((3, 12, 10, 2))
        p[0, :, :, 1] = 1
        p[1, :, :, 0] = 1
        p[2, :5, :, 0] = 1
        p[2, 5:, :, 1] = 1
        masks = np.ones((1, 12, 10), bool)
        self.assertTrue(refine(p, masks, 2, [0], 0, np.zeros((3, 5))).all())
