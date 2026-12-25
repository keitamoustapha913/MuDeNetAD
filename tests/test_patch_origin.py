import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.patch_origin import PatchOrigin, RegionInventory, density
from normal_parts.patch_origin_results import metrics, verify


class TestPatchOrigin(unittest.TestCase):
    def test_density_rewards_nearby_matches(self):
        region = np.ones((40, 40), bool)
        colors = np.array([[0.0], [1.0]])
        checker = np.indices(region.shape).sum(0) % 2
        grouped = np.zeros_like(checker)
        grouped[:20] = 1
        self.assertTrue(
            (
                density(grouped[..., None], region, colors)
                > density(checker[..., None], region, colors)
            ).all()
        )

    def test_local_and_region_masks(self):
        labels = np.array([[0, 0], [1, 1]])
        model = PatchOrigin(
            None,
            None,
            None,
            labels,
            np.eye(2),
            [],
            np.array([0.8, 0.8]),
            np.ones((2, 2)),
            0.95,
            np.array([False, True]),
        )
        image = np.zeros((8, 8, 3), np.uint8)
        prior = np.zeros((8, 8), bool)
        observation = np.array([[0, 1], [1, 1]]), np.array([0.5, 1.0])
        with (
            patch.object(model, "measure", return_value=observation),
            patch.object(model, "mass", return_value=np.zeros((2, 2))),
        ):
            masks = model.masks(image, prior)
            self.assertEqual(masks["origin"].sum(), 16)
            self.assertEqual(masks["variable"].sum(), 48)
            prior[6, 6] = True
            self.assertEqual(model.masks(image, prior)["variable"].sum(), 17)
        model.reliable = 0.9
        self.assertEqual(model.masks(image, prior), {})

    def test_missing_peak_suppresses_exchange(self):
        vacancy = SimpleNamespace(threshold=0)
        model = RegionInventory(None, 1, None, vacancy)
        row = np.zeros((4, 3))
        row[2, 2] = -1
        self.assertIsNone(model.predict(None, row))

    def test_recount(self):
        root = Path(__file__).resolve().parents[1]
        records = json.loads(
            (root / "normal_parts_patch_origin_results.json").read_text()
        )
        verify(root, records)
        for record in records["breakfast_box"].values():
            rows = record["images"]
            prior, origin, mixture, variable, inventory = [
                metrics(rows, key)
                for key in ("prior", "origin", "mixture", "variable", "inventory")
            ]
            self.assertGreater(origin["dice"], prior["dice"])
            self.assertGreater(variable["mean"], origin["mean"])
            self.assertLess(variable["clean"], mixture["clean"])
            self.assertGreater(inventory["overlap"], variable["overlap"])
            self.assertEqual(sorted(record["expected"]), [1, 2])
