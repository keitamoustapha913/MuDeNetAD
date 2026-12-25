import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.pixel_context import (
    PixelDetector,
    fit,
    predict_center,
    responses,
    support,
)
from normal_parts.pixel_context_results import audit, run


class PixelContextTests(unittest.TestCase):
    def test_blind_center_and_intensity_translation(self):
        data = np.random.default_rng(42).integers(256, size=(3, 24, 24), dtype=np.uint8)
        net = fit(data, 42, steps=2)
        x = torch.from_numpy(data).float()[:, None]
        pred = predict_center(net, x)
        x[:, :, 12, 12] += 120
        self.assertTrue(
            torch.equal(pred[:, :, 10, 10], predict_center(net, x)[:, :, 10, 10])
        )
        torch.testing.assert_close(
            predict_center(net, x + 20),
            predict_center(net, x) + 20,
            atol=1e-4,
            rtol=1e-5,
        )
        first = next(responses(net, data))
        self.assertEqual(first.shape, (2, 20, 20))
        np.testing.assert_array_equal(first, next(responses(net, data)))

    def test_connected_support(self):
        field = np.zeros((80, 80))
        field[20, 10:65] = 1.5
        field[20, 10] = 3
        field[22, 10] = 2
        self.assertFalse(support(field, 3).any())
        region = support(field, 2)
        self.assertTrue(region[20, 12])
        self.assertFalse(region[22, 10])
        self.assertFalse(region[20, 64])

    def test_preserve_old_masks_and_require_joint(self):
        prior, model = Mock(), Mock()
        detector = PixelDetector(prior, model)
        image = np.zeros((10, 10, 3), np.uint8)
        first = np.eye(10, dtype=bool)
        prior.predict.return_value = first
        self.assertIs(detector.predict(image), first)
        model.proposals.assert_not_called()
        prior.predict.return_value = np.zeros_like(first)
        model.proposals.return_value = {"neural": first}
        self.assertFalse(detector.predict(image).any())
        model.proposals.return_value = {"joint": first}
        self.assertIs(detector.predict(image), first)

    def test_invalid_union(self):
        rows = {"good/001": [0, 0, 0]}
        for masks in (
            {"joint": [0, 0, 4]},
            {"joint": [0, 0, 4], "neural": [0, 0, 2], "blur": [0, 0, 2]},
        ):
            with self.assertRaises(ValueError):
                audit(rows, {"limits": [2, 3], "images": {"good/001": [0, masks]}})

    def test_all_five(self):
        results = run(Path(__file__).resolve().parents[1])
        self.assertEqual(len(results), 5)
        for name, pairs in results.items():
            self.assertEqual(set(pairs), {"42", "7"})
            for seed, r in pairs.items():
                with self.subTest(name=name, seed=seed):
                    prior = r["prior"]
                    now = r["joint"]["metrics"]
                    self.assertEqual(
                        prior["logical_anomalies"], now["logical_anomalies"]
                    )
                    self.assertEqual(prior["clean"], now["clean"])
                    for group in (
                        "logical_anomalies",
                        "structural_anomalies",
                        "combined",
                    ):
                        self.assertTrue(now[group]["passed"])
                    if name == "breakfast_box":
                        for group in ("structural_anomalies", "combined"):
                            self.assertLess(
                                now[group]["misses"], prior[group]["misses"]
                            )
                            self.assertGreater(now[group]["mean"], prior[group]["mean"])
                    else:
                        self.assertEqual(now, prior)
