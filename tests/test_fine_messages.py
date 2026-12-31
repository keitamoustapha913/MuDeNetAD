import unittest

import numpy as np
import torch

from fine_links import BoundaryNet
from fine_messages import Refine, maps, messages


class MessageTests(unittest.TestCase):
    def test_links_are_symmetric_without_wraparound(self):
        state = torch.arange(1, 7).reshape(1, 1, 2, 3).float()
        edges = torch.cat((state + 10, state + 20), 1)
        result = messages(state, edges)[0]
        self.assertEqual(result[:, 0, 1].tolist(), [3, 12, 1, 11, 5, 22, 0, 0])
        self.assertEqual(result[:, 1, 2].tolist(), [0, 0, 5, 15, 0, 0, 3, 23])
        self.assertEqual(result[:, 0, 0].tolist(), [2, 11, 0, 0, 4, 21, 0, 0])

    def test_refinement_starts_matched_and_preserves_base(self):
        x = np.random.default_rng(42).integers(256, size=(5, 25, 26, 3), dtype=np.uint8)
        base = BoundaryNet.fit(x, 7, steps=2)
        original = base.fields(x)
        initial = Refine.fit_pair(base, x, 9, steps=0)
        self.assertTrue(
            all(
                torch.equal(a, b)
                for a, b in zip(
                    initial["neighbors"].parameters(),
                    initial["edges"].parameters(),
                    strict=True,
                )
            )
        )
        nets = Refine.fit_pair(base, x, 9, steps=2)
        rows = list(maps(base, nets, x))
        np.testing.assert_array_equal(original, np.stack([r["raw"] for r in rows]))
        self.assertTrue(all(np.isfinite(v).all() for r in rows for v in r.values()))

    def test_no_edge_control_ignores_barriers(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x = torch.rand(2, 1, 8, 7)
            edges = torch.randn(2, 2, 8, 7)
            control = Refine(False)
            model = Refine(True)
            self.assertTrue(torch.equal(control(x, edges), control(x, -edges)))
            self.assertFalse(torch.equal(model(x, edges), model(x, -edges)))

    def test_compare_disjoint_alerts_and_partial_changes(self):
        from fine_message_audit import compare

        before = {"g/a": [2, 1, 1], "g/b": [5, 1, 2], "g/c": [10, 0, 1]}
        after = {"g/a": [2, 2, 2], "g/c": [10, 0, 2], "g/d": [3, 2, 3]}
        totals = compare(before, after, "g")
        self.assertEqual(totals["improved"], 2)
        self.assertEqual(totals["worsened"], 1)
        self.assertEqual(totals["new_hits"], 1)
        self.assertEqual(totals["lost_hits"], 1)
