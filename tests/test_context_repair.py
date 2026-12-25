import unittest

import numpy as np
import torch

from normal_parts.context_repair import Repair, RepairNet, effects, exchange
from normal_parts.distant_prediction import evidence


class ContextRepairTest(unittest.TestCase):
    def test_exact_effect_matches_replacing_one_cell(self):
        rng = np.random.default_rng(42)
        w = rng.normal(size=(12, 12))
        for i in range(0, 12, 3):
            w[i : i + 3, i : i + 3] = 0
        observed = rng.normal(size=(5, 12))
        r = observed - observed @ w
        changes = effects(r.reshape(5, 2, 2, 3), w).reshape(5, 4, 3).sum(2)
        for i in range(4):
            cell = slice(3 * i, 3 * i + 3)
            modified = observed.copy()
            modified[:, cell] -= r[:, cell]
            after = modified - modified @ w
            before = r.copy()
            before[:, cell] = 0
            np.testing.assert_allclose(
                changes[:, i], (before**2 - after**2).sum(1), atol=1e-10
            )

    def test_preserves_hidden_block_model(self):
        rng = np.random.default_rng(13)
        train = rng.normal(size=(37, 16, 16, 2)).astype("f")
        query = rng.normal(size=(6, 16, 16, 2)).astype("f")
        model = Repair.fit(train)
        data = evidence(train, query)
        residual, _, _ = model.describe(query)
        np.testing.assert_allclose(
            residual, (data[..., 0] - data[..., 1]).numpy(), atol=1e-6
        )

    def test_whole_cell_exchange_preserves_location(self):
        images = np.arange(12 * 16 * 16 * 6).reshape(12, 16, 16, 6)
        edited, mask = exchange(images, 10)
        np.testing.assert_array_equal((edited != images).all(-1), mask)
        np.testing.assert_array_equal(edited % (16 * 16 * 6), images % (16 * 16 * 6))
        self.assertTrue((mask.sum((1, 2)) >= 4).all())

    def test_plain_model_has_no_access_to_repair(self):
        rng = np.random.default_rng(7)
        data = rng.normal(size=(4, 16, 16, 18)).astype("f")
        sets = [(torch.from_numpy(data).permute(0, 3, 1, 2), torch.zeros(4, 1, 16, 16))]
        model = RepairNet.fit(sets, 42, repair=False, steps=2)
        altered = data.copy()
        altered[..., 12:] = 100
        np.testing.assert_array_equal(model.score(data), model.score(altered))
        self.assertFalse((data[..., 12:] == 0).all())

    def test_paired_uses_dice_including_false_positive_area(self):
        from normal_parts.context_repair_results import paired

        rows = [
            (10, {"a": [2, 2], "b": [3, 20]}),
            (10, {"a": [2, 5], "b": [2, 2]}),
            (5, {"a": [0, 0], "b": [0, 9]}),
        ]
        self.assertEqual(paired(rows, "a", "b"), {"better": 1, "worse": 1, "equal": 1})

    def test_shift_control_preserves_area(self):
        from normal_parts.context_repair_results import SHIFTED, unshift

        maps = {k: [1, 0, 0, 0, 2, 9] for k in SHIFTED}
        maps.update({k + "_shift": [0, 9] for k in SHIFTED})
        self.assertEqual(set(unshift({"case": [2, maps]})["case"][1]), set(SHIFTED))
        maps["direct_shift"][1] = 8
        with self.assertRaises(ValueError):
            unshift({"case": [2, maps]})
