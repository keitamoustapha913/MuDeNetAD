import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.component_shadow import (
    ComponentShadow,
    ShadowContext,
    fit,
    limits,
    samples,
)
from normal_parts.component_shadow_results import audit, replay


class ShadowTests(unittest.TestCase):
    def test_patch_pairs_and_hard_examples(self):
        images = np.full((2, 128, 128, 3), 200, np.uint8)
        x = samples(images, 42, n=20)
        self.assertEqual(x.shape, (40, 3, 32, 32))
        self.assertTrue(torch.equal(x, samples(images, 42, n=20)))
        self.assertTrue((x[:20] > x[20:]).flatten(1).any(1).all())
        random = torch.randn_like(x)
        with torch.random.fork_rng(devices=[]):
            a = fit(random, 42, True, steps=2)
            b = fit(random, 42, False, steps=2)
        self.assertFalse(torch.equal(a[0].weight, b[0].weight))

    def test_independent_limits_ignore_corners_and_unseen_types(self):
        z = np.zeros((3, 5, 5))
        z[:, 0, 0] = 90
        z[:, 2, 2] = [4, 6, 2]
        np.testing.assert_array_equal(limits(z, np.array([0, 1, 1]), 3), [4, 6, np.inf])

    def test_second_peak_must_be_near_and_on_same_instance(self):
        model = ComponentShadow(None, None, 64, np.array([5.0]), np.array([8.0]))
        image = np.zeros((180, 180, 3), np.uint8)
        row = np.array([[80, 80], [130, 130], [0, 0]])
        scores = np.full((2, 25, 25), -1.0)
        scores[0, 12, [12, 18, 23]] = [7, 2, 1]
        scores[1, 12, 12] = 4

        def segment(im, pt, r):
            m = np.zeros(im.shape[:2], bool)
            m[pt[1], pt[0]] = True
            return m, m

        with (
            patch.object(model, "inspect", return_value=(np.array([0, 0]), scores)),
            patch("normal_parts.component_shadow.segment", side_effect=segment),
        ):
            out = model.proposals(image, row)
        self.assertNotIn("full", out)
        self.assertEqual(out["types"]["whole"].sum(), 3)
        self.assertEqual(out["types"]["nearby"].sum(), 2)
        self.assertTrue(out["types"]["nearby"][80, 104])
        self.assertFalse(out["types"]["nearby"][130, 130])

    def test_prior_precedence(self):
        prior = Mock()
        mask = np.eye(2, dtype=bool)
        prior.predict.return_value = mask
        self.assertIs(ShadowContext(prior, None, Mock()).predict(None), mask)
        self.assertIs(ShadowContext(prior).predict(None), mask)

    def test_incomplete_measurements(self):
        with self.assertRaises(ValueError):
            audit({"a": [1, 0, 0]}, {"images": {}})

    def test_archive(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads(
            (root / "normal_parts_component_shadow_results.json").read_text()
        )
        self.assertEqual(set(data), {"breakfast_box"})
        reports = replay(root)
        for seed, expected in (("42", 44), ("7", 53)):
            misses = 0
            for pairs in reports.values():
                metrics = pairs[seed]["metrics"]
                for key in ("combined", "logical_anomalies", "structural_anomalies"):
                    self.assertTrue(metrics[key]["passed"])
                self.assertEqual(metrics["logical_anomalies"]["misses"], 0)
                misses += metrics["structural_anomalies"]["misses"]
            self.assertEqual(misses, expected)
            modes = data["breakfast_box"][seed]["controls"]
            self.assertFalse(modes["hard_pooled_padded"]["changes"])
            chosen = modes["hard_types_padded"]
            self.assertGreater(
                chosen["report"]["structural_anomalies"]["mean"],
                modes["hard_types_single"]["report"]["structural_anomalies"]["mean"],
            )
            self.assertEqual(
                chosen["report"]["clean"],
                modes["hard_pooled_padded"]["report"]["clean"],
            )
