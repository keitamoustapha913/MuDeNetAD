import unittest

import numpy as np
import torch
from scipy.spatial.distance import cdist

from normal_parts.bag_decoder import learn, replace, score
from normal_parts.bag_flow import Inventory, compare, signature


class InventoryTest(unittest.TestCase):
    def test_same_set_different_counts(self):
        cost = cdist([[0], [0], [0], [2]], [[0], [0], [2], [2]], "sqeuclidean")
        for side in compare(cost, False):
            self.assertEqual(side.sum(), 0)
        for side in compare(cost, True):
            self.assertEqual(side.sum(), 4)

    def test_expected_and_observed_order(self):
        incoming, missing = compare(np.array([[100, 12], [2, 100]]), True)
        np.testing.assert_array_equal(incoming, [12, 2])
        np.testing.assert_array_equal(missing, [2, 12])

    def test_permutation_changes_only_position_sensitive_costs(self):
        x = np.random.default_rng(42).normal(90, 20, (5, 4, 4, 6)).astype("f")
        a = x.reshape(5, 16, 6)
        np.testing.assert_array_equal(signature(a), signature(a[:, ::-1]))
        fields = Inventory.fit(x).evaluate(x[:, ::-1, ::-1])
        self.assertAlmostEqual(fields["free_once_in"].sum(), 0)
        self.assertGreater(fields["local_once_in"].sum(), 0)
        self.assertGreater(fields["fixed"].sum(), 0)

    def test_mask_is_replaced_and_only_contains_familiar_values(self):
        grids = np.arange(4 * 16 * 16).reshape(4, 16, 16, 1)
        changed, mask = replace(grids, 42)
        np.testing.assert_array_equal((changed != grids)[..., 0], mask.numpy())
        for a, b in zip(grids, changed, strict=True):
            self.assertTrue(np.isin(b, a).all())

    def test_ablation_excludes_unique_channels(self):
        x = torch.zeros(5, 9, 16, 16)
        model = learn([(x, torch.ones(5, 16, 16))], 42, 5, steps=1)
        _, expected = score(model, x, 2)
        x[:, 5:] = 10
        _, actual = score(model, x, 2)
        np.testing.assert_array_equal(expected, actual)

    def test_alarm_reuses_only_relative_outline(self):
        from normal_parts.bag_decoder_check import gate

        records = {
            "good/001": [0, {"net": [50, 0, 0, 7, 0, 4]}],
            "logical_anomalies/001": [10, {"net": [0, 1, 0, 0, 8, 10]}],
            "structural_anomalies/001": [10, {"net": [50, 1, 10, 10, 9, 10]}],
        }
        result = gate(records, "net", [1, 2, 2, 3, 1], 2)
        self.assertEqual(result["metrics"]["clean"], 0)
        self.assertEqual(result["metrics"]["logical_anomalies"]["mean"], 80)
        self.assertEqual(result["metrics"]["structural_anomalies"]["mean"], 0)
        with self.assertRaises(ValueError):
            gate(records, "net", [1], 1)

    def test_full_matching_comparison(self):
        import json
        from pathlib import Path

        from normal_parts.bag_flow_results import summarize

        records = json.loads(Path("normal_parts_bag_flow.json").read_text())
        self.assertEqual(len(list(summarize(records))), 13)
        for group in records.values():
            self.assertGreater(
                group["free_once_in"]["energy_auc"],
                group["free_reuse_in"]["energy_auc"],
            )
            self.assertAlmostEqual(
                group["free_once_in"]["energy_auc"],
                group["free_once_out"]["energy_auc"],
            )

    def test_same_alarm_across_networks(self):
        import json
        from pathlib import Path

        from normal_parts.bag_flow_results import summarize

        records = json.loads(Path("normal_parts_bag_gate.json").read_text())
        self.assertEqual(len(list(summarize(records))), 22)
        for group in records.values():
            for kind in ("fixed", "free_once_in", "free_reuse_in"):
                alarms = {
                    group[k + "_" + kind]["metrics"]["clean"]
                    for k in ("1_42", "1_7", "9_42", "9_7", "transfer")
                }
                self.assertEqual(len(alarms), 1)
