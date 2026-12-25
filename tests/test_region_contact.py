import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.region_contact import (
    MaterialContact,
    RegionContact,
    confirm_inventory,
    contacts,
    interior_pairs,
)
from normal_parts.region_contact_results import METHODS, audit, verify


class TestRegionContact(unittest.TestCase):
    def test_interleaving_increases_contact(self):
        labels = np.zeros((54, 70), int)
        labels[5:49, 6:35] = 1
        labels[5:49, 35:64] = 2
        pairs = interior_pairs(labels, 3)
        self.assertEqual(np.argwhere(pairs).tolist(), [[1, 2]])
        origin = SimpleNamespace(codes=range(3), coverage=np.array([0.8] * 3))
        normal = contacts(labels, 3)
        model = MaterialContact(pairs, normal)
        changed = np.array([1.0, 0.5, 0.5])
        self.assertEqual(model.mixed(origin, labels, changed).size, 0)
        mixed = labels.copy()
        mixed[5:49, 6:64] = 1 + np.indices((44, 58))[1] % 2
        self.assertEqual(model.mixed(origin, mixed, changed).tolist(), [1, 2])
        self.assertEqual(model.mixed(origin, mixed, np.ones(3)).size, 0)
        self.assertEqual(
            model.mixed(origin, mixed, np.array([1, 0.1, 0.9]), supported=True).size, 0
        )
        self.assertEqual(
            model.mixed(origin, mixed, changed, supported=True).tolist(), [1, 2]
        )

    @patch("normal_parts.region_contact.appearances", return_value=np.zeros((2, 3)))
    def test_confirm_inventory(self, _):
        scan = Mock()
        inv = scan.inventory
        inv.region = np.eye(5, dtype=bool)
        inv.net.expected = np.array([1, 1])
        inv.net.limit = 2
        inv.vacancy.threshold = 1
        scan.detector.locate.return_value = (np.zeros((3, 2)), np.array([3, 3, 0]))
        before = inv.region.copy()
        before[1, 0] = True
        direct = np.zeros_like(before)
        direct[2, 2] = True
        scan.base.masks.return_value = {"path": direct}
        scan.origin.masks.return_value = {"origin": direct}
        for kinds, margin in [([1, 1], 3), ([0, 1], 1), ([0, 1], 3)]:
            inv.net.identify.return_value = (np.array([kinds]), np.array([margin]))
            result = confirm_inventory(scan, None, before)
            if kinds == [0, 1] and margin == 3:
                self.assertEqual(result.sum(), 2)
                self.assertTrue(result[1, 0] and result[2, 2])
            else:
                np.testing.assert_array_equal(result, before)

    def test_other_routes_unchanged(self):
        prior = Mock()
        prior.predict.return_value = np.eye(6, dtype=bool)
        model = RegionContact(prior, None)
        self.assertIs(model.predict(None), prior.predict.return_value)

    def test_audit_rejects_lost_hits(self):
        row = {key: [8, 2, 4] for key in METHODS}
        row["expected"] = [8, 1, 6]
        with self.assertRaisesRegex(ValueError, "expansion"):
            audit(
                {
                    "images": {"a": row},
                    "limits": [[1]],
                    "spread": [[0]],
                    "pairs": [[False]],
                },
                {"images": {"a": row["prior"]}},
            )

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_region_contact_results.json").read_text()
        )
        reports = verify(runs, root)["breakfast_box"]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["breakfast_box"][seed]["images"]), 275)
            result = report["guarded"]
            self.assertTrue(result["logical_anomalies"]["passed"])
            self.assertTrue(result["combined"]["passed"])
            self.assertGreater(
                result["structural_anomalies"]["dice"],
                report["prior"]["structural_anomalies"]["dice"],
            )

            self.assertEqual(
                result["logical_anomalies"], report["prior"]["logical_anomalies"]
            )
            self.assertEqual(result["clean"], report["prior"]["clean"])
