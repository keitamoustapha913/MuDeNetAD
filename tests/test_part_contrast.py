import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.mobile_wave import MobileWave
from normal_parts.part_contrast import (
    align,
    broad_masks,
    faint_mask,
    faint_model,
    insertions,
    neighborhood,
    refine,
)
from normal_parts.part_contrast_results import METHODS, audit, verify


class TestPartContrast(unittest.TestCase):
    def test_recover_shifted_boundaries_and_hole(self):
        y, x = np.ogrid[:140, :140]
        r = np.hypot(y - 70, x - 70)
        p = np.hypot(y - 68, x - 73)
        target = (r < 42) & (r > 14)
        proposal = (p < 38) & (p > 18)
        image = np.repeat(np.uint8(target)[:, :, None] * 230, 3, axis=2)
        out = refine(image, proposal)
        self.assertLess((out ^ target).sum(), (proposal ^ target).sum() / 2)
        self.assertFalse(out[70, 70])
        self.assertFalse(refine(image * 0, proposal).any())
        self.assertFalse(refine(image, proposal & False).any())

    def test_preserve_other_alerts_and_partial_matches(self):
        matcher = Mock(limit=0.3, train_limit=0.4)
        mask = np.eye(16, dtype=bool)
        image = np.zeros((16, 16, 3), np.uint8)
        prior = mask.copy()
        prior[0, 4] = True
        matcher.proposals.return_value = [(0.5, mask, mask)]
        np.testing.assert_array_equal(align(prior, matcher, image), prior & ~mask)
        matcher.proposals.return_value = [(0.4, mask, mask)]
        np.testing.assert_array_equal(align(prior, matcher, image), prior)
        prior[0, 0] = False
        matcher.proposals.return_value = [(0.6, mask, mask)]
        np.testing.assert_array_equal(align(prior, matcher, image), prior)

    def test_generate_only_from_available_donors(self):
        images = np.full((2, 96, 96, 3), 150, np.uint8)
        masks = np.zeros(images.shape[:3], np.uint8)
        self.assertIsNone(insertions(images, masks))
        masks[1, 30:60, 40:50] = 1
        gen = insertions(images, masks)
        a, b = [gen(None, images[0], np.random.default_rng(42)) for _ in range(2)]
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        self.assertGreater(a[1].sum(), 0)
        self.assertTrue(np.all(images == 150))

    def test_threshold_and_connected_region(self):
        net = MobileWave()
        logits = np.zeros((32, 32), "f")
        logits[6:12, 6:12] = 4
        logits[21:25, 21:25] = 5
        net.response = Mock(return_value=(4, (16, 16), logits))
        net.limit = 4
        image = np.zeros((64, 64, 3), np.uint8)
        self.assertFalse(faint_mask(net, image).any())
        net.limit = 3
        mask = faint_mask(net, image)
        self.assertTrue(mask[16, 16])
        self.assertFalse(mask[45, 45])
        self.assertIsNone(faint_model(Mock(route="stationary"), None, None, 42))

    def test_reject_cross_branch_change(self):
        row = {key: [8, 2, 4] for key in METHODS}
        row["faint"] = [8, 3, 5]
        prior = {"images": {"a": {"resolved": row["prior"]}}}
        with self.assertRaisesRegex(ValueError, "branch"):
            audit({"images": {"a": row}, "limits": 1.0, "broad_limit": 1.0}, prior)

    def test_archived_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_part_contrast_results.json").read_text()
        )
        reports = verify(runs, root)["screw_bag"]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["screw_bag"][seed]["images"]), 341)
            self.assertLess(report["edges"]["clean"], report["prior"]["clean"])
            self.assertTrue(report["full"]["logical_anomalies"]["passed"])
            self.assertEqual(report["full"]["clean"], report["edges"]["clean"])
            self.assertLess(
                report["full"]["structural_anomalies"]["misses"],
                report["edges"]["structural_anomalies"]["misses"],
            )
            for metric in ("dice", "mean"):
                self.assertGreater(
                    report["edges"]["structural_anomalies"][metric],
                    report["prior"]["structural_anomalies"][metric],
                )
                self.assertGreaterEqual(
                    report["full"]["structural_anomalies"][metric],
                    report["edges"]["structural_anomalies"][metric],
                )

    def test_broad_area_beats_isolated_peak(self):
        net = MobileWave()
        z = np.zeros((80, 80), "f")
        z[5, 5] = 12
        z[36:53, 36:53] = 3
        z[53:60, 36:53] = 1
        net.region = np.s_[2:-2, 2:-2]
        score, (x, y) = neighborhood(z, net.region)
        self.assertAlmostEqual(score, 3.0)
        self.assertEqual((x, y), (88, 88))
        net.response = Mock(return_value=(12, (10, 10), z))
        image = np.zeros((160, 160, 3), np.uint8)
        net.broad_limit = score
        self.assertFalse(any(mask.any() for mask in broad_masks(net, image)))
        net.broad_limit = score - 0.1
        strong, whole = broad_masks(net, image)
        self.assertTrue(strong[y, x])
        self.assertFalse(whole[10, 10])
        self.assertTrue(np.all(whole[strong]))
        self.assertGreater(whole.sum(), strong.sum())
