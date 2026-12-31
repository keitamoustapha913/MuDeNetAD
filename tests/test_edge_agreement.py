import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import edge_agreement as edge
from normal_parts.edge_agreement_results import combine


class EdgeAgreementTests(unittest.TestCase):
    def test_limit_uses_only_overlapping_pairs(self):
        rows = np.array([[0, 0.2, 0], [0.5, 0.4, 0.7], [0.9, 0.9, 0.95]])
        self.assertAlmostEqual(edge.threshold(rows), 0.7)
        self.assertIsNone(edge.threshold(rows[:1]))
        self.assertFalse(edge.accept(True, 1, None))
        self.assertTrue(edge.accept(False, 0, None))

    def test_agreement_without_accuracy_cannot_replace(self):
        rows = np.array([[0.97, 0.2, 0.2], [0.98, 0.2, 0.15]])
        self.assertIsNone(edge.replacement_limit(rows))
        self.assertIsNone(edge.replacement_limit(np.empty((0, 3))))
        rows[:, 2] = 0.96
        self.assertAlmostEqual(edge.replacement_limit(rows), 0.975)

    def test_live_and_replayed_choice(self):
        image = np.zeros((8, 8, 3), "B")
        old = np.eye(8, dtype=bool)
        learned = np.zeros_like(old)
        learned[:2, :2] = True
        median = learned.copy()
        median[0, 0] = False
        score = edge.agreement(median, learned)
        for limit in (0.8, 0.95):
            for prior in (old, np.zeros_like(old)):
                with patch.object(edge, "views", return_value=(median, learned)):
                    live = edge.predict(
                        object(), image, prior, np.array([[limit, 0.9, 0.95]])
                    )
                items = {"k": (4, [[int((prior & learned).sum()), int(prior.sum())]])}
                record = {
                    "limit": limit,
                    "validation": [[limit, 0.9, 0.95]],
                    "proposals": {"k": [[4, 4, 4], [4, 3, 3], score]},
                }
                counts = combine(items, record)["k"][1][-1]
                self.assertEqual(counts, [(live & learned).sum(), live.sum()])
                expected = old if prior.any() and limit > score else learned
                np.testing.assert_array_equal(live, expected)

    def test_reject_invalid_archive(self):
        items = {"k": (3, [[0, 0]])}
        record = {"limit": 0.8, "validation": [[0.8, 0.4, 0.3]], "proposals": {}}
        for entry in (
            [[4, 1, 1], [3, 1, 1], 1],
            [[3, 1, 3], [3, 0, 0], 0.1],
            [[3, 1, 1], [3, 1, 2], 0.9],
        ):
            record["proposals"]["k"] = entry
            with self.assertRaises(ValueError):
                combine(items, record)
        record["limit"] = 0.7
        record["proposals"] = {}
        with self.assertRaises(ValueError):
            combine(items, record)
