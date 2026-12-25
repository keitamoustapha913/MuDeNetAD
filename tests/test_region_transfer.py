import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.patch_origin_results import metrics
from normal_parts.region_transfer import RegionTransfer


class TestRegionTransfer(unittest.TestCase):
    def test_select_local_evidence(self):
        image = np.zeros((8, 8, 3), np.uint8)
        prior = np.ones((8, 8), bool)
        inventory = SimpleNamespace(
            region=prior, vacancy=SimpleNamespace(masks=[None] * 3, threshold=0.0)
        )
        model = RegionTransfer(None, prior, None, None, None, None, np.ones(4))
        fields = np.zeros((8, 8, 4))
        fields[:2, :2, 2:] = 2
        row = np.ones((4, 3))
        with patch.object(model, "fields", return_value=fields):
            masks = model.masks(image, prior, row, inventory)
            self.assertEqual(masks["transfer"].sum(), 4)
            self.assertTrue(masks["contrast"].all())
            self.assertTrue(masks["outside"].all())
            fields[:2, :2, 1] = 2
            self.assertTrue(
                model.masks(image, prior, row, inventory)["consensus"].all()
            )
            self.assertEqual(
                model.masks(image, np.zeros_like(prior), row, inventory)[
                    "consensus"
                ].sum(),
                4,
            )
            row[0, 2] = -1
            self.assertTrue(model.masks(image, prior, row, inventory)["transfer"].all())
            row[0, 2] = 1
            fields[..., 3] = 1
            self.assertTrue(model.masks(image, prior, row, inventory)["transfer"].all())

    def test_replacement_comparison(self):
        rows = {
            "logical_anomalies/001": {
                "area": 100,
                "truth": 10,
                "inventory": [7, 30],
                "transfer": [6, 10],
            }
        }
        self.assertEqual(metrics(rows, "transfer")["improved"], 1)
        self.assertEqual(metrics(rows, "transfer")["dice"], 60.0)

    def test_both_seeds(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "normal_parts_patch_origin_results.json"
        )
        for run in json.loads(path.read_text())["breakfast_box"].values():
            rows = run["images"]
            final = metrics(rows, "consensus")
            self.assertGreater(final["mean"], 80)
            self.assertGreater(final["dice"], metrics(rows, "inventory")["dice"])
            self.assertEqual(final["worse"], 0)
            self.assertEqual(final["overlap"], 82)
            self.assertEqual(final["clean"], metrics(rows, "inventory")["clean"])
            self.assertEqual(final["structural"], 28)
            for method in ("contrast", "outside", "transfer"):
                self.assertGreater(
                    metrics(rows, method)["overlap"],
                    metrics(rows, "inventory")["overlap"],
                )
