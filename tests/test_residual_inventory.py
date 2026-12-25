import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.residual_inventory import (
    ResidualDetector,
    ResidualInventory,
    calibrate,
    profile,
)
from normal_parts.residual_inventory_results import decisions, run


class ResidualInventoryTests(unittest.TestCase):
    def test_learn_radius_and_outside_floor(self):
        data = np.array(
            [[[4, 8, 12, 16], [3, 4, 4, 1]], [[4, 8, 12, 16], [4, 6, 6, 2]]]
        )
        self.assertEqual(calibrate(data), (2, 5))
        self.assertIsNone(calibrate(data[:, :, 2:]))
        self.assertIsNone(calibrate(data[:, :, :2]))
        data[0, 1, 2:] = 0
        self.assertIsNone(calibrate(data))

    def test_profile_grid(self):
        image = np.zeros((40, 42, 3), np.uint8)
        scan = Mock(region=np.ones(image.shape[:2], bool), index=2)
        field = torch.zeros((1, 1, 6, 7))
        field[0, 0, 0, 0] = 1.6
        field[0, 0, 0, 1] = 1.5
        field[0, 0, 3, 4] = 2
        scan.texture.return_value = field
        available, active = profile(scan, image, (15, 15))
        self.assertEqual(available.sum(), 42)
        self.assertEqual(active.sum(), 2)
        self.assertEqual(active[0], 1)
        self.assertEqual(active[5], 1)

    def test_only_new_shortages_replace_prior(self):
        prior = Mock()
        detector = Mock()
        detector.locate.return_value = ([0, 1], [1, 0])
        scan = Mock(limits=[0, 0, 0, 10, 12])
        scan.space.predict.return_value = np.eye(10, dtype=bool)
        model = ResidualInventory(scan, detector, 2, 6)
        combined = ResidualDetector(prior, model)
        image = np.zeros((10, 10, 3), np.uint8)
        for measurement in [None, (9, 3), (10, 6)]:
            with patch.object(model, "evaluate", return_value=measurement):
                self.assertIs(combined.predict(image), prior.predict.return_value)
        with patch.object(model, "evaluate", return_value=(10, 5)):
            self.assertIs(combined.predict(image), scan.space.predict.return_value)

    def test_invalid_remaining_counts(self):
        data = {
            "minimum": 2,
            "radius": 1,
            "images": {"good/000": [0, [8, 9, [0, 0, 1]]]},
        }
        with self.assertRaises(ValueError):
            decisions({"good/000": [0, 0, 0]}, data)

    def test_replay(self):
        report = run(Path(__file__).resolve().parents[1])
        self.assertEqual(len(report["products"]), 5)
        for seed, study in report["mobile_only"].items():
            added = study["combined"]["added"]
            if seed in ("0", "11", "123"):
                self.assertTrue(added)
            for key, (t, h, p) in added.items():
                self.assertTrue(key.startswith("logical_anomalies/"))
                self.assertGreater(2 * h / (t + p), 0.9)
        for name, pairs in report["products"].items():
            self.assertEqual(set(pairs), {"42", "7"})
            for seed, r in pairs.items():
                with self.subTest(name=name, seed=seed):
                    prior = r["prior"]
                    now = r["combined"]["metrics"]
                    self.assertEqual(now["clean"], prior["clean"])
                    self.assertEqual(
                        now["structural_anomalies"], prior["structural_anomalies"]
                    )
                    for group in (
                        "logical_anomalies",
                        "structural_anomalies",
                        "combined",
                    ):
                        self.assertTrue(now[group]["passed"])
                    if name == "screw_bag" and seed == "7":
                        for group in ("logical_anomalies", "combined"):
                            for metric in ("dice", "mean"):
                                self.assertGreater(
                                    now[group][metric], prior[group][metric]
                                )
                    else:
                        self.assertEqual(now, prior)
