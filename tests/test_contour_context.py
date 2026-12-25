import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.contour_context import ContourContext
from normal_parts.contour_context_results import previous, verify
from normal_parts.logical_scan_results import summarize
from normal_parts.mask_denoising import alternatives, contrast_core, example


class ContourTests(unittest.TestCase):
    def test_synthetic_targets(self):
        images = np.full((2, 90, 90, 3), 100, np.uint8)
        x, y = example(images, np.random.default_rng(42))
        self.assertEqual(x.shape, (4, 64, 64))
        self.assertEqual(y.shape, (64, 64))
        self.assertEqual(set(np.unique(y)), {0, 1})
        self.assertEqual(set(np.unique(x[3])), {-1, 1})

    def test_excess_margin_and_no_contrast(self):
        image = np.zeros((100, 100, 3), np.uint8)
        mask = np.zeros(image.shape[:2], bool)
        mask[20:80, 20:80] = True
        self.assertIsNone(contrast_core(image, mask))
        image[20:80, 20:56] = 200
        core = contrast_core(image, mask)
        self.assertIsNotNone(core)
        self.assertTrue(core[45, 40])
        self.assertFalse(core[45, 75])
        self.assertFalse((core & ~mask).any())
        self.assertIsNone(contrast_core(image, np.ones_like(mask)))

    def test_empty_and_union(self):
        image = np.zeros((64, 64, 3), np.uint8)
        mask = np.zeros(image.shape[:2], bool)
        self.assertFalse(alternatives(None, image, mask)["combined"].any())
        mask[20:30, 20:30] = True
        net = Mock(return_value=torch.zeros((1, 1, 42, 42)))
        result = alternatives(net, image, mask)
        self.assertTrue(result["combined"][mask].all())
        self.assertGreater(result["combined"].sum(), mask.sum())

    def test_unchanged_route(self):
        prior = Mock(check=None)
        with patch(
            "normal_parts.contour_context.VerifiedPair.learn", return_value=prior
        ):
            model = ContourContext.learn(None, None)
        self.assertIs(model.predict(None), prior.predict.return_value)

    def test_integrated(self):
        root = Path(__file__).resolve().parents[1]
        archive = json.loads(
            (root / "normal_parts_contour_context_results.json").read_text()
        )
        old, mobile = previous(root)
        fresh = verify(archive, root)
        self.assertEqual(len(fresh), 5)
        for product, pairs in fresh.items():
            for seed, rows in pairs.items():
                reference = old[product][seed]
                if product not in mobile:
                    self.assertEqual(rows, reference)
                    continue
                before = summarize(reference)
                after = summarize(rows)
                for category in (
                    "logical_anomalies",
                    "combined",
                    "structural_anomalies",
                ):
                    self.assertGreater(
                        after[category]["dice"], before[category]["dice"]
                    )
                    self.assertEqual(
                        after[category]["misses"], before[category]["misses"]
                    )
