import unittest

import numpy as np
import torch

from normal_parts import site_material_flow as flow


class MaterialFlowTests(unittest.TestCase):
    def setUp(self):
        left = np.indices((24, 40))[1] < 20
        self.regions = np.stack([left, ~left])

    def test_paired_contamination_and_disappearance(self):
        normal = self.regions.transpose(1, 2, 0).astype("f")
        mixed = np.full_like(normal, 0.5)
        missing = np.zeros_like(normal)
        missing[..., 0] = 1
        data = normal[None], np.stack([normal, mixed, missing]), normal[None]
        alarms = flow.mixed_regions(data, self.regions, [np.array([0, 1])])
        np.testing.assert_array_equal(
            alarms, [[False, False], [True, True], [False, False]]
        )

    def test_indistinct_training_skips_pair(self):
        normal = np.full((1, 24, 40, 2), 0.5, "f")
        alarms = flow.mixed_regions(
            (normal, normal, normal), self.regions, [np.array([0, 1])]
        )
        self.assertFalse(alarms.any())

    def test_each_region_uses_its_own_validation_maximum(self):
        values = np.ones((4, 24, 40), "f")
        values[:, :, -20:] = 4
        values[2, 10, 5] = 2
        values[3] = 100
        fields = flow.calibrated(values, self.regions, 2, width=1)
        self.assertEqual(fields[0, 10, 5], 2)
        self.assertEqual(fields[0, 10, 25], 1)
        self.assertEqual(fields[1, 10, 25], 25)
        interior = flow.calibrated(values, self.regions, 2, width=1, margin=2)
        self.assertFalse(interior[:, :, 19:21].any())

    def test_uneven_batches_preserve_coordinates(self):
        c = flow.context(self.regions)
        q = np.zeros((9, 24, 40, 18), "f")
        q[-1, ..., 1] = 3
        model = (lambda x, p: x[..., 1] + p[..., 0], torch.zeros(18), torch.ones(18))
        result = flow.scores(model, q, c)
        self.assertEqual(result.shape, (9, 24, 40))
        np.testing.assert_allclose(result[-1] - result[0], 3, atol=1e-6)
        self.assertGreater(result[0, -1, 0], result[0, 0, 0])

    def test_outline_ignores_disconnected_weaker_region(self):
        a = np.zeros((24, 40), "f")
        a[1:3, 2:4] = 1
        self.assertFalse(flow.outline(a, a.shape).any())
        a[20:22, 2:4] = 2
        mask = flow.outline(a, a.shape)
        self.assertEqual(mask.sum(), 4)
        self.assertTrue(mask[20, 2])

    def test_foreign_material_must_exceed_healthy_amount(self):
        regions = np.stack([np.indices((12, 30))[1] // 10 == i for i in range(3)])
        normal = np.dstack([*regions, np.zeros_like(regions[0])]).astype("f")
        bad = normal.copy()
        bad[:5, :5] = [0, 1, 0, 0]
        absent = normal.copy()
        absent[:, :10] = [0, 0, 0, 1]
        data = normal[None], np.stack([normal, bad, absent]), normal[None]
        fields, shortage = flow.transfer(data, regions, [np.array([1, 2])])
        np.testing.assert_array_equal(fields.sum((1, 2)), [0, 25, 0])
        np.testing.assert_array_equal(shortage, [False, True, True])

    def test_background_in_paired_material_is_a_gap(self):
        normal = np.dstack([*self.regions, np.zeros_like(self.regions[0])]).astype("f")
        bad = normal.copy()
        bad[2:4, 2:4] = [0, 0, 1]
        data = normal[None], np.stack([bad, normal]), normal[None]
        fields, shortage = flow.transfer(data, self.regions, [np.array([0, 1])])
        np.testing.assert_array_equal(fields.sum((1, 2)), [4, 0])
        self.assertFalse(shortage.any())

    def test_inventory_and_material_priority(self):
        empty = np.zeros((5, 24, 40), "f")
        foreign = empty.copy()
        foreign[3, 4, 5] = 1
        calls = []

        def unseen(i):
            calls.append(i)
            return np.ones((24, 40), "f")

        mixed = np.zeros((5, 2), bool)
        mixed[0] = True
        changes = list(
            flow.proposals(
                self.regions,
                mixed,
                empty,
                empty,
                [True, True, False, False, False],
                [False, False, True, False, False],
                foreign,
                (unseen, 2, range(5)),
            )
        )
        self.assertTrue(changes[0][-1].all())
        self.assertIsNone(changes[1][-1])
        self.assertIsNone(changes[2][-1])
        self.assertEqual(changes[3][-1].sum(), 1)
        self.assertFalse(changes[4][-1].any())
        self.assertEqual(calls, [4])
        self.assertTrue(all(len(row) == len(flow.POLICIES) - 1 for row in changes))
