import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.variant_scan import VariantScan, combine
from normal_parts.variant_scan_results import METHODS, audit, verify


class TestVariantScan(unittest.TestCase):
    def test_intersection_or_preferred_when_disjoint(self):
        old = np.array([True, True, False])
        new = np.array([False, True, True])
        masks = combine(old, new, new)
        np.testing.assert_array_equal(masks["consensus"], [False, True, False])
        self.assertIs(masks["preferred"], new)
        self.assertIs(masks["fallback"], old)
        disjoint = ~old
        self.assertIs(combine(old, disjoint, disjoint)["consensus"], disjoint)

    def test_recover_only_silent_predictions(self):
        prior, variant, evidence = Mock(), Mock(), Mock()
        model = VariantScan(prior, variant, evidence)
        empty = np.zeros((2, 2), bool)
        prior.predict.return_value = empty
        evidence.predict.return_value = ~empty
        variant.predict.return_value = (empty.astype(float), ["conflict_1"])
        self.assertFalse(model.predict(None).any())
        variant.predict.return_value = ((~empty).astype(float), [])
        self.assertTrue(model.predict(None).all())
        evidence.predict.assert_not_called()
        variant.predict.return_value = (empty.astype(float), [])
        self.assertTrue(model.predict(None).all())
        evidence.predict.assert_called_once_with(variant, None)

    def test_silent_registered_view_does_not_restore_prior_alarm(self):
        prior, variant = Mock(), Mock()
        prior.predict.return_value = np.eye(4, dtype=bool)
        variant.predict.return_value = (np.zeros((4, 4)), [])
        self.assertFalse(VariantScan(prior, variant, None).predict(None).any())

    def test_other_routes_unchanged(self):
        prior = Mock()
        prior.predict.return_value = np.eye(4, dtype=bool)
        self.assertIs(
            VariantScan(prior, None, None).predict(None), prior.predict.return_value
        )

    def test_reject_overwriting_an_alarm(self):
        row = {m: [8, 2, 4] for m in METHODS}
        row["recovered"] = [8, 3, 5]
        with self.assertRaisesRegex(ValueError, "Invalid recovery"):
            audit(
                {"images": {"a": row}, "events": {"a": []}, "boxes": [[1, 2, 3, 4]]},
                {"images": {"a": row["prior"]}},
            )

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_variant_scan_results.json").read_text())
        reports = verify(runs, root)["juice_bottle"]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["juice_bottle"][seed]["images"]), 330)
            for metric in ("logical_anomalies", "combined", "structural_anomalies"):
                self.assertTrue(report["recovered"][metric]["passed"])
            for metric in ("mean", "dice"):
                self.assertGreater(
                    report["recovered"]["structural_anomalies"][metric],
                    report["prior"]["structural_anomalies"][metric],
                )
