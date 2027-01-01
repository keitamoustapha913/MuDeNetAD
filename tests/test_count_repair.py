import unittest

import numpy as np
import torch

from count_repair import Fields, Repair, exchange
from count_repair_report import audit
from masked_inventory import inventory


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.labels = torch.randint(
            32, (8, 16, 64), generator=torch.Generator().manual_seed(7)
        )

    def test_synthetic_counts(self):
        bank = inventory(self.labels)
        observed, extra = exchange(bank, 64)
        self.assertTrue(((extra >= 0) & (extra <= observed)).all())
        torch.testing.assert_close(observed.sum(-1), torch.ones(64, 16))
        self.assertTrue((extra > 0).any())

    def test_local_isolated(self):
        bank = inventory(self.labels)
        net = Repair(bank, False)
        changed = bank.clone()
        changed[:, 1:] = changed[:, 1:].roll(1, 0)
        torch.testing.assert_close(net(bank)[:, 0], net(changed)[:, 0])

    def test_determinism(self):
        order = torch.arange(1024)
        one = Fields(self.labels, 42, steps=3)(None, self.labels)
        two = Fields(self.labels, 42, steps=3)(None, self.labels, inverse=order)
        np.testing.assert_array_equal(one, two)
        self.assertEqual(one.shape, (8, 4, 32, 32))
        self.assertTrue(np.isfinite(one).all())

    def test_coverage(self):
        self.assertEqual(len(list(audit())), 60)

    def test_intervention(self):
        from count_repair_pairs import intervention
        from count_repair_report import intervention_scores

        bank = inventory(self.labels)
        observed = intervention(Repair(bank, False), bank)
        self.assertEqual(observed[:3], [128, 0, 128])
        self.assertEqual(len(list(intervention_scores())), 10)

    def test_representation_limit(self):
        from count_repair_bound import optimum

        labels = np.array([[0, 1, 1], [0, 2, 3], [2, 2, 3]])
        truth = np.array([[1, 1, 1], [0, 0, 1], [0, 0, 0]], bool)
        best = 0
        for combination in range(16):
            selected = (combination & (1 << labels)) > 0
            best = max(
                best, 2 * (truth & selected).sum() / (truth.sum() + selected.sum())
            )
        self.assertAlmostEqual(optimum(labels, truth), best)

    def test_saved_limits(self):
        import json
        from pathlib import Path

        totals = 0
        files = list(Path(".").glob("repair_bound_*.txt"))
        self.assertEqual(len(files), 5)
        for path in files:
            name, n, values = json.loads(path.read_text())
            self.assertEqual(path.stem, "repair_bound_" + name)
            self.assertTrue(all(0 <= v <= values[0] <= 1 for v in values))
            totals += n
        self.assertEqual(totals, 561)

    def test_grid_consistency(self):
        import json
        from pathlib import Path

        logical = physical = 0
        for path in Path(".").glob("repair_grid_*.txt"):
            product, groups = json.loads(path.read_text())
            name, n, values = json.loads(
                Path(f"repair_bound_{product}.txt").read_text()
            )
            self.assertEqual(name, product)
            self.assertEqual(groups["logical_anomalies"][0], n)
            self.assertAlmostEqual(groups["logical_anomalies"][1][0], values[0])
            logical += n
            physical += groups["structural_anomalies"][0]
            for _, (a, b, c) in groups.values():
                self.assertTrue(0 <= a <= b <= c <= 1)
        self.assertEqual((logical, physical), (561, 432))
