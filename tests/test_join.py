import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.join import JoinDetector, edit, fit_field, fit_profile
from normal_parts.landmark_pair import LandmarkPair


class JoinTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((72, 112), bool)
        self.mask[32:40] = True

    def test_synthetic_targets_distinguish_fragments_from_overlaps(self):
        for mode in range(8):
            sample, target = edit(
                self.mask.astype("f"), np.random.default_rng(42), mode, 8
            )
            if mode in (0, 7):
                self.assertFalse(target.any())
            elif mode in (5, 6):
                self.assertTrue(target.any())
                np.testing.assert_array_equal(sample - self.mask, target)
            else:
                self.assertTrue(target[self.mask].any())
                self.assertFalse(target[:, [0, -1]].any())

    def test_abstain_without_valid_normals(self):
        for bad in ([], [self.mask[:, :80]], [~np.ones_like(self.mask)]):
            self.assertIsNone(JoinDetector.learn([self.mask], bad, 8, 42))
            self.assertIsNone(JoinDetector.learn(bad, [self.mask], 8, 42))

    def test_calibration_and_rng_isolation(self):
        validation = np.roll(self.mask, 5, axis=0)
        state = torch.get_rng_state()
        with (
            patch(
                "normal_parts.join.fit_profile",
                side_effect=lambda *a, **kw: fit_profile(*a, steps=2, **kw),
            ),
            patch(
                "normal_parts.join.fit_field",
                side_effect=lambda *a: fit_field(*a, steps=2),
            ),
        ):
            detector = JoinDetector.learn([self.mask], [validation], 8, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for mask in (self.mask, validation, self.mask[:, :12], self.mask * 0):
            self.assertIsNone(detector.detect(mask))

    def test_both_views_must_exceed_normal_maximum(self):
        scores = np.zeros(112)
        scores[0] = 100
        scores[40] = 1
        detector = JoinDetector(lambda _: scores, None, 8, 1, 2)
        with patch("normal_parts.join.field") as field:
            self.assertIsNone(detector.detect(self.mask))
            field.assert_not_called()
            scores[40] = 2
            field.return_value = 2.0 * self.mask
            self.assertIsNone(detector.detect(self.mask))
            field.return_value = 3.0 * self.mask
            np.testing.assert_array_equal(detector.detect(self.mask * 4), self.mask)

    def test_prediction_respects_crop_and_existing_interruption(self):
        pair = LandmarkPair()
        pair.net = Mock()
        pair.net.classify.return_value = [0, 0]
        pair.gap_limit = 10
        pair.density = 8
        pair.relation = Mock()
        pair.relation.accepts.return_value = True
        pair.observe = Mock(
            return_value=SimpleNamespace(
                middle=self.mask, start=12, kind=0, density=8, features=None
            )
        )
        pair.continuity = Mock()
        pair.join = Mock()
        pair.join.detect.return_value = self.mask
        out = np.zeros((72, 140), np.uint8)
        points = np.array([[12, 30], [124, 30]])
        pair.continuity.detect.return_value = ~self.mask
        self.assertEqual(pair.score(None, points, out), "interruption")
        pair.join.detect.assert_not_called()
        pair.continuity.detect.return_value = None
        self.assertEqual(pair.score(None, points, out), "join")
        np.testing.assert_array_equal(out, np.pad(self.mask, ((0, 0), (12, 16))))

    def test_archive_reconstructs_both_runs_from_changed_counts(self):
        import json
        from pathlib import Path

        folder = Path(__file__).resolve().parents[1]
        audit = json.loads((folder / "normal_parts_join_results.json").read_text())
        previous = json.loads((folder / audit["baseline"]).read_text())
        for seed, run in audit["runs"].items():
            baseline = previous["runs"][audit["category"]][seed]
            self.assertEqual(run["baseline_sha256"], baseline["png_sha256"])
            counts = baseline["counts"].copy()
            self.assertEqual(len(run["changes"]), 5)
            for key, (old, new, _) in run["changes"].items():
                self.assertEqual(counts[key], old)
                self.assertEqual(old[2], new[2])
                self.assertGreater(new[0] * sum(old[1:]), old[0] * sum(new[1:]))
                counts[key] = new
            for group, result in run["results"].items():
                rows = [
                    v
                    for k, v in counts.items()
                    if group == "combined" or k.startswith(("good/", group + "/"))
                ]
                h, p, t = map(sum, zip(*rows))
                individual = [2 * a / (b + c) for a, b, c in rows if c]
                self.assertAlmostEqual(result["dice"], 2 * h / (p + t))
                self.assertAlmostEqual(
                    result["macro_anomaly_dice"], np.mean(individual)
                )
                self.assertEqual(result["zero_overlap"], individual.count(0))
                self.assertGreater(result["dice"], baseline["results"][group]["dice"])
