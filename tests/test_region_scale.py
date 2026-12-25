import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.region_scale import RegionScale, agrees, project, sizes, types
from normal_parts.region_scale_results import METHODS, audit, verify


class TestRegionScale(unittest.TestCase):
    def test_vote_on_variable_number_of_landmarks(self):
        image = np.zeros((80, 80, 3), "uint8")
        row = np.array([[20, 30, 1], [50, 15, 2], [5, 4, -1]])
        net = Mock(side_effect=lambda x: torch.zeros(len(x), 1))
        np.testing.assert_array_equal(sizes(net, image, row, 10), [1.0, 1.0])
        net = Mock(side_effect=lambda x: torch.tensor([[2.0, 0.0], [1.0, 3.0]]))
        labels = types(net, image, row, 10)
        self.assertTrue(agrees(labels, [1, 1]))
        self.assertFalse(agrees(labels, [2, 0]))

    def test_projection_expands_the_learned_shape(self):
        y, x = np.mgrid[-10:11:2, -10:11:2]
        template = (abs(y) <= 4) & (abs(x) <= 8)
        vacancy = SimpleNamespace(
            masks=[template, template, ~template], coords=np.dstack([x, y])
        )
        small = project(vacancy, [50, 40], (80, 100), 1)
        big = project(vacancy, [50, 40], (80, 100), 1.5)
        self.assertTrue(small[40, 50])
        self.assertFalse(big[51, 50])
        self.assertTrue(big[40, 61])
        self.assertGreater(big.sum(), small.sum())

    def test_unavailable_inventory(self):
        prior = Mock()
        mask = np.eye(10, dtype=bool)
        prior.masks.return_value = {"full": mask}
        self.assertIs(RegionScale(prior, None).predict(None), mask)

    @patch("normal_parts.region_scale.sizes")
    def test_absent_landmark_blocks_replacement(self, estimate):
        prior = Mock()
        before = np.eye(10, dtype=bool)
        prior.masks.return_value = {"full": before, "supported": before}
        scan = prior.scan
        scan.inventory.region = np.ones_like(before)
        scan.detector.locate.return_value = (
            np.array([[2, 3], [6, 7], [8, 9]]),
            np.array([3, -1, -2]),
        )
        self.assertIs(RegionScale(prior, Mock()).predict(None), before)
        estimate.assert_not_called()

    def test_inconsistent_scale_control(self):
        row = {key: [8, 2, 4] for key in METHODS}
        row["scaled"] = [8, 3, 7]
        with self.assertRaisesRegex(ValueError, "scale"):
            audit(
                {"images": {"a": row}, "limit": 1.1, "spread": 0.1},
                {"images": {"a": {"full": row["prior"]}}},
            )

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_region_scale_results.json").read_text())
        reports = verify(runs, root)["breakfast_box"]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["breakfast_box"][seed]["images"]), 275)
            for metric in ("logical_anomalies", "combined", "structural_anomalies"):
                self.assertGreater(
                    report["joined"][metric]["dice"], report["prior"][metric]["dice"]
                )
            self.assertLess(report["joined"]["clean"], report["prior"]["clean"])
