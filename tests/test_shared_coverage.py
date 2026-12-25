import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_coverage import (
    CoverageDetector,
    SharedCoverage,
    counts,
    fit,
    pair,
    visible,
)
from normal_parts.shared_coverage_results import audit, run


class SharedCoverageTests(unittest.TestCase):
    def test_role_exchange_invariant_to_codes_and_rotation(self):
        labels = np.tile(np.repeat([0, 1, 2, 3], 4), (8, 1))
        maps = np.repeat(labels[None], 10, axis=0)
        maps[::2, :, 3] = 1
        maps[1::2, :, 4] = 0
        maps[0, 0, 1] = 3
        self.assertEqual(pair(labels, maps)[1], (0, 1))
        permutation = np.array([7, 3, 5, 1])
        transformed = pair(
            np.rot90(permutation[labels]), np.rot90(permutation[maps], axes=(1, 2))
        )
        self.assertEqual(transformed[1], (3, 7))
        self.assertEqual(transformed[0], pair(labels, maps)[0])
        self.assertEqual(counts(labels, maps, (0, 1)).sum(), 1)
        self.assertIsNone(pair(labels, labels[None]))
        self.assertIsNone(pair(labels, (labels ^ 1)[None]))
        self.assertIsNone(pair(labels % 2, maps % 2))

    def test_joint_shortage_requires_both_roles_and_material_left(self):
        labels = np.tile(np.repeat([0, 1, 2], 4), (12, 1))
        origin = Mock(labels=labels)
        model = SharedCoverage(
            origin, (0, 1), 0.1, np.array([2, 2]), None, np.ones_like(labels)
        )
        observed = labels.copy()
        origin.measure.return_value = observed, None
        image = np.zeros((48, 48, 3), np.uint8)
        observed[:2, :4] = 2
        self.assertFalse(model.proposals(image))
        observed[:2, 4:8] = 2
        with patch("normal_parts.shared_coverage.visible", return_value=observed != 2):
            masks = model.proposals(image)
        self.assertTrue(masks["joint"].any())
        observed[:, :4] = 2
        self.assertFalse(model.proposals(image))

    def test_distillation_no_position_input(self):
        train = np.random.default_rng(42).integers(
            256, size=(4, 32, 32, 3), dtype=np.uint8
        )
        state = torch.get_rng_state()
        net = fit(42, np.eye(8, dtype=bool), train, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        field = visible(net, np.zeros_like(train[0]))
        self.assertEqual(np.unique(field).size, 1)

    def test_detector_fallback(self):
        prior = Mock()
        im = np.zeros((8, 8, 3), np.uint8)
        model = Mock()
        model.proposals.return_value = {}
        detector = CoverageDetector(prior, model)
        self.assertIs(detector.predict(im), prior.predict.return_value)
        model.proposals.return_value = {"joint": np.eye(8)}
        self.assertIs(detector.predict(im), model.proposals.return_value["joint"])
        prior.predict.assert_called_once()

    def test_invalid_archive(self):
        study = {
            "reliability": 0.85,
            "fit": None,
            "images": {"good/000": [0, {"joint": [0, 0, 12]}]},
        }
        with self.assertRaises(ValueError):
            audit({"good/000": [0, 0, 0]}, study)

    def test_replay(self):
        data = run(Path(__file__).resolve().parents[1])
        self.assertEqual(len(data), 5)
        for name, pairs in data.items():
            self.assertEqual(set(pairs), {"42", "7"})
            for seed, r in pairs.items():
                with self.subTest(name=name, seed=seed):
                    prior = r["prior"]
                    now = r["joint"]["metrics"]
                    self.assertEqual(now["clean"], prior["clean"])
                    self.assertEqual(
                        now["structural_anomalies"], prior["structural_anomalies"]
                    )
                    self.assertEqual(now["logical_anomalies"]["misses"], 0)
                    for group in (
                        "logical_anomalies",
                        "structural_anomalies",
                        "combined",
                    ):
                        self.assertTrue(now[group]["passed"])
                    if name == "breakfast_box":
                        self.assertEqual(len(r["joint"]["changes"]), 4)
                        for group in ("logical_anomalies", "combined"):
                            for metric in ("dice", "mean"):
                                for other in (
                                    prior,
                                    r["coarse"]["metrics"],
                                    r["separate"]["metrics"],
                                ):
                                    self.assertGreater(
                                        now[group][metric], other[group][metric]
                                    )
                    else:
                        self.assertFalse(r["joint"]["changes"])
