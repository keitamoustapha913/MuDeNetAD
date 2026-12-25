import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.attachment_rank import AttachmentContext, accept, crops, fit_tips
from normal_parts.attachment_rank_check import shorten
from normal_parts.attachment_rank_results import decisions, previous, summary
from normal_parts.logical_scan_results import summarize


class AttachmentRankTests(unittest.TestCase):
    def test_alignment_and_clipped_context(self):
        v = np.broadcast_to(np.arange(106, dtype=np.uint8), (2, 49, 106))
        tips = crops(v, np.array([1, 100]))
        self.assertEqual(tips.shape, (2, 49, 24))
        self.assertEqual((tips[0, 0, :16] == -1).sum(), 16)
        self.assertEqual(tips[1, 0, -1].item(), 105 / 128 - 1)
        self.assertEqual(tips[1, 0, 16].item(), 100 / 128 - 1)

    def test_artificial_cut_preserves_actual_tip_and_anchor(self):
        x = np.broadcast_to(np.arange(106, dtype=np.uint8), (2, 49, 106))
        y = shorten(x, np.array([55, 81]), 25)
        np.testing.assert_array_equal(y[:, :, :16], x[:, :, :16])
        np.testing.assert_array_equal(y[:, 0, 25], [55, 81])
        with self.assertRaises(ValueError):
            shorten(x, np.array([25, 81]), 30)

    def test_reversed_examples_affect_fit(self):
        rng = np.random.default_rng(42)
        x = rng.integers(0, 256, (20, 49, 106), dtype=np.uint8)
        ends = np.full(20, 54)
        hard = crops(x, ends + 7)
        left = fit_tips(x, ends, 42, steps=2)
        right = fit_tips(x, ends, 42, steps=2, hard=hard)
        self.assertFalse(torch.equal(left[0].weight, right[0].weight))

    def test_conflict_requires_support(self):
        prior = np.eye(10, dtype=bool)
        proposal = np.fliplr(prior)
        row = np.array([[0, 1, 7], [2, 3, 4], [4, 5, 0]])
        self.assertTrue(accept(prior, proposal, [35, 55], row, 3))
        self.assertFalse(accept(prior, proposal, [35, 55], row, 4))
        self.assertFalse(accept(prior, proposal, [15, 55], row, 3))
        self.assertFalse(accept(prior, prior, [35, 55], row, 3))
        self.assertFalse(accept(prior, proposal, [35, 55], row, 3, rule="fallback"))
        self.assertTrue(accept(prior, proposal, [35, 55], row, 4, rule="separate"))
        self.assertFalse(accept(prior, np.zeros_like(prior), [35, 55], row, 3))

    def test_inactive_and_active_adapter(self):
        before = np.eye(4, dtype=bool)
        image = np.zeros((4, 4, 3))
        prior = Mock()
        prior.predict.return_value = before
        self.assertIs(AttachmentContext(prior, None, None, 0).predict(image), before)
        detector = Mock()
        detector.locate.return_value = (np.zeros((3, 2)), np.array([6, 5, 0]))
        model = AttachmentContext(prior, detector, Mock(), 1.0)
        candidate = np.fliplr(before)
        with patch(
            "normal_parts.attachment_rank.proposals",
            return_value=([], [], [], [33, 81], {"contrast": candidate}),
        ):
            self.assertIs(model.predict(image), candidate)

    def test_incomplete_measurements(self):
        with self.assertRaises(ValueError):
            decisions({}, {"good/000": [0, 0, 0]})

    def test_archive(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads(
            (root / "normal_parts_attachment_rank_results.json").read_text()
        )
        reports = summary(root)
        previous_rows = previous(root)
        routes = json.loads((root / "normal_parts_consensus_results.json").read_text())
        self.assertEqual(set(data), {"screw_bag"})
        for name, pairs in previous_rows.items():
            for seed, rows in pairs.items():
                self.assertEqual(routes[name][seed]["active"], name in data)
                if name in data:
                    record = data[name][seed]
                    probe = record["probe"]
                    self.assertLess(
                        probe["reverse"]["contrast"], probe["reverse"]["tip"]
                    )
                    self.assertGreater(probe["0.45"]["contrast"], probe["0.45"]["half"])
                    before = summarize(rows)
                    rows = rows | record["priority"]["supported"]["changes"]
                    after = reports[name][seed]["metrics"]
                    self.assertEqual(after["logical_anomalies"]["misses"], 0)
                    self.assertEqual(after, summarize(rows))
                    self.assertEqual(
                        after["structural_anomalies"], before["structural_anomalies"]
                    )
                    self.assertEqual(after["clean"], before["clean"])
                    for group in ("logical_anomalies", "combined"):
                        for metric in ("dice", "mean"):
                            self.assertGreater(
                                after[group][metric], before[group][metric]
                            )
                for group in ("logical_anomalies", "combined", "structural_anomalies"):
                    self.assertTrue(summarize(rows)[group]["passed"])
