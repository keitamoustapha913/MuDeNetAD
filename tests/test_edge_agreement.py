import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from normal_parts import edge_agreement as edge
from normal_parts.edge_agreement_results import combine
from normal_parts.edge_prior import pack, recount, unpack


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
                spatial = {}
                if prior.any() and score >= limit:
                    with self.assertRaises(ValueError):
                        combine(items, record)
                    spatial["k"] = pack(prior, median, learned, live, learned)
                counts = combine(items, record, spatial)["k"][1][-1]
                self.assertEqual(counts, [(live & learned).sum(), live.sum()])
                expected = old if prior.any() and limit > score else learned
                np.testing.assert_array_equal(live, expected)

    def test_separate_damage_retained(self):
        old = np.zeros((20, 30), bool)
        old[:5, 10:20] = True
        old[12:16, 14:18] = True
        learned = np.zeros_like(old)
        learned[:3, 8:22] = True
        expected = learned.copy()
        expected[12:16, 14:18] = True
        before = old.copy()
        result = edge.merge(old, learned, learned)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(old, before)
        record = pack(old, learned, learned, result, expected)
        self.assertEqual(recount(record, *record["counts"][:3], 1), [58, 58])
        record["counts"][-1][2] -= 1
        with self.assertRaises(ValueError):
            recount(record, *record["counts"][:3], 1)

    def test_contact_must_be_shared(self):
        old = np.zeros((10, 20), bool)
        old[:3, :3] = True
        old[6:9, 10:14] = True
        median = np.zeros_like(old)
        median[:3, 2:10] = True
        learned = np.zeros_like(old)
        learned[:3, 3:11] = True
        np.testing.assert_array_equal(edge.merge(old, median, learned), old | learned)

    def test_secondary_marks_on_reconstructed_masks(self):
        path = (
            Path(__file__).resolve().parents[1] / "normal_parts_edge_prior_results.json"
        )
        records = json.loads(path.read_text())
        for seed in ("42", "7"):
            record = records["breakfast_box"][seed]["structural_anomalies/002"]
            prior, median, learned = unpack(record)
            self.assertEqual((prior & median & learned).sum(), 321)
            np.testing.assert_array_equal(edge.merge(prior, median, learned), learned)
            for y in range(32, 481, 64):
                for x in range(32, 545, 64):
                    mark = np.zeros_like(prior)
                    mark[y - 4 : y + 5, x - 4 : x + 5] = True
                    self.assertFalse((mark & (prior | median | learned)).any())
                    np.testing.assert_array_equal(
                        edge.merge(mark | prior, median, learned), mark | learned
                    )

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
