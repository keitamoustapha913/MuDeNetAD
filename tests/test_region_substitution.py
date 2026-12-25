import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.logical_scan_results import summarize
from normal_parts.mixture import Balance
from normal_parts.region_balance import BagNet, fit, suppress
from normal_parts.region_substitution import RegionSubstitution, SubstitutionContext
from normal_parts.region_substitution_results import (
    BAGS,
    COVERAGE,
    previous,
    replay,
    summarize_study,
)


class RegionSubstitutionTests(unittest.TestCase):
    def test_suppression_resamples_within_image(self):
        x = torch.arange(16 * 32 * 2).view(16, 32, 2).float()
        y = suppress(x)
        self.assertEqual(x.shape, y.shape)
        for before, after in zip(x, y, strict=True):
            self.assertTrue((before[:, None] == after[None]).all(-1).any(0).all())
            self.assertLessEqual(len(after.unique(dim=0)), 24)
        net = BagNet(2)
        torch.testing.assert_close(net(y), net(y.flip(1)))

    def test_bag_can_detect_equal_mean_substitution(self):
        x = torch.tensor([-1.0, 0.0, 0.0, 1.0]).repeat(64, 32).unsqueeze(-1)
        for seed in (42, 7):
            net = fit(x, seed, steps=250)
            self.assertGreater(net(x * 0)[0].item(), net(x)[0].item())

    def test_peak_prevents_whole_region_alarm(self):
        labels = np.array([[0, 0, 1], [0, 0, 1]])
        model = Mock(
            mask=labels == 0,
            balance=Balance(np.array([0.01, 0.01]), np.array([0.6, 0.6])),
        )
        detector = RegionSubstitution(
            labels,
            {
                0: (
                    model,
                    np.array([0.1, 0.1]),
                    np.array([0.3, 0.3]),
                    np.array([0.8, 0.8]),
                )
            },
        )
        with patch("normal_parts.region_substitution.concentration") as observe:
            for row, peak, expected in [
                ([0.09, 0.7], 0.8, True),
                ([0.09, 0.7], 0.9, False),
                ([0.1, 0.7], 0.8, False),
                ([0.09, 0.6], 0.8, False),
            ]:
                observe.return_value = (np.full((2, 3, 2), peak), np.full(2, peak))
                model.measure.return_value = np.array(row)
                result = detector.masks(np.zeros((2, 3, 3)))["supported"]
                np.testing.assert_array_equal(result, (labels == 0) & expected)

    def test_prior_precedence(self):
        prior = Mock()
        branch = Mock()
        mask = np.eye(2, dtype=bool)
        prior.predict.return_value = mask
        detector = SubstitutionContext(prior, branch)
        self.assertIs(detector.predict(None), mask)
        branch.masks.assert_not_called()
        prior.predict.return_value = ~np.ones_like(mask)
        branch.masks.return_value = {"supported": mask}
        self.assertIs(detector.predict(None), mask)
        self.assertFalse(SubstitutionContext(prior, None).predict(None).any())

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            replay(
                {"k": [10, 0, 0]}, {"images": {"k": {"shared": [10, 11, 11]}}}, COVERAGE
            )

    def test_archived_fallback(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads(
            (root / "normal_parts_region_substitution_results.json").read_text()
        )
        baseline = previous(root)
        reports = summarize_study(data, baseline)
        self.assertEqual(len(reports), 5)
        for seed in ("42", "7"):
            self.assertEqual(
                sum(pair[seed]["images"] for pair in reports.values()), 1568
            )
            for pair in reports.values():
                for group in ("logical_anomalies", "structural_anomalies", "combined"):
                    self.assertTrue(pair[seed]["metrics"][group]["passed"])
        self.assertEqual(data.keys(), baseline.keys())
        for name, pairs in baseline.items():
            for seed, rows in pairs.items():
                studies = data[name][seed]
                before = summarize(rows)
                if name != "breakfast_box":
                    self.assertIsNone(studies)
                    continue
                for study, record in studies.items():
                    modes = COVERAGE if study == "coverage" else BAGS
                    self.assertEqual(set(modes), record["controls"].keys())
                    for v in record["controls"].values():
                        for k, (truth, hit, pred) in v["changes"].items():
                            self.assertEqual(rows[k], [truth, 0, 0])
                            self.assertTrue(0 <= hit <= min(truth, pred))
                        self.assertEqual(summarize(rows | v["changes"]), v["report"])
                selected = studies["coverage"]["controls"]["supported"]
                self.assertEqual(set(selected["changes"]), {"logical_anomalies/006"})
                after = selected["report"]
                self.assertEqual(
                    after["structural_anomalies"], before["structural_anomalies"]
                )
                self.assertEqual(after["clean"], before["clean"])
                self.assertEqual(after["logical_anomalies"]["misses"], 0)
                for key in ("combined", "logical_anomalies"):
                    for metric in ("dice", "mean"):
                        self.assertGreater(after[key][metric], before[key][metric])
