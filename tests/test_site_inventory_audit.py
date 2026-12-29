import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from normal_parts import site_inventory_check as evaluator
from normal_parts.site_inventory_audit import load


class InventoryAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "sample.csv"

    def test_round_trip_from_predictor_preserves_ids_and_pixel_order(self):
        for group in ("good", "logical_anomalies", "structural_anomalies"):
            path = self.root / "test" / group / "007.png"
            path.parent.mkdir(parents=True)
            path.touch()
        image = np.zeros((4, 4, 3), np.uint8)
        mask = np.eye(4, dtype=bool)
        truth = np.zeros_like(mask)
        truth[:2, :3] = True
        records = []
        with (
            patch.object(evaluator, "load_normals", return_value=[image]),
            patch.object(evaluator, "read", return_value=image),
            patch.object(evaluator, "load_mask", return_value=truth),
            patch.object(evaluator.Inventory, "learn") as fit,
            patch("builtins.print"),
        ):
            fit.return_value.predict.return_value = mask
            for seed in (42, 7):
                evaluator.check(self.root, seed, records=records)
        evaluator.save_counts(self.root, {"sample": records})
        data = load(self.path)
        self.assertEqual(data[7], data[42])
        self.assertEqual(data[42]["logical_anomalies/007"], (6, 2, 4))
        self.assertEqual(data[42]["good/007"], (0, 0, 4))
        with self.assertRaises(FileExistsError):
            evaluator.save_counts(self.root, {"sample": records})

    def test_require_both_seeds(self):
        with self.assertRaises(ValueError):
            evaluator.save_counts(self.root, {"sample": [(42, "good", "001", 0, 0, 0)]})
        self.assertFalse(self.path.exists())

    def test_reject_duplicate_and_unpaired_records(self):
        header = "seed,group,image,predicted,annotated,overlap\n"
        row = "42,good,001,0,0,0\n"
        for rows in [row, row + row, row + "7,good,002,0,0,0\n"]:
            self.path.write_text(header + rows)
            with self.assertRaises(ValueError):
                load(self.path)
