import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.crease_context import CreaseContext, CreaseDetector, contrast
from normal_parts.crease_context_results import audit, run
from normal_parts.crease_trace import edit, frame, sample, trace


class CreaseTests(unittest.TestCase):
    def test_both_flanks_required(self):
        image = np.full((41, 41, 3), 150, np.uint8)
        image[19:22] = 50
        self.assertEqual(contrast(image)[:, 0].argmax(), 0)
        self.assertEqual(contrast(np.rot90(image))[:, 0].argmax(), 12)
        image[:19] = 50
        self.assertEqual(contrast(image)[0, 0], 0)

    def test_frame_and_projection(self):
        a = np.full((128, 128, 3), 160, np.uint8)
        m = frame((60, 65), np.pi / 2, 1.5)
        np.testing.assert_allclose(m @ [47.5, 23.5, 1], [60, 65])
        self.assertEqual(sample(a, m).shape, (48, 96, 3))
        net = torch.nn.Conv2d(8, 1, 1)
        with torch.no_grad():
            net.weight.zero_()
            net.bias.fill_(1)
        z = trace(net, a, (60, 65), np.pi / 2, 1)
        self.assertGreater(z[105, 60], 0)
        self.assertLess(z[65, 100], -2)

    def test_synthetic_edit_keeps_inputs(self):
        a = np.full((48, 96, 3), 160, np.uint8)
        x, y = edit(a, np.random.default_rng(42))
        self.assertTrue((a == 160).all())
        self.assertTrue(y.any())
        self.assertTrue((x[y > 0] < 160).any())
        self.assertLess(y.mean(), 0.5)

    @patch("normal_parts.crease_context.spots", return_value=[])
    def test_no_candidates(self, _):
        model = CreaseContext(None, 64, None, None, None, {}, None)
        self.assertEqual(model.proposals(None, None), ({}, []))

    def test_preserve_prior_prediction(self):
        before = np.ones((4, 4), bool)
        prior = Mock()
        prior.predict.return_value = before
        model = CreaseDetector(prior, Mock(), Mock())
        self.assertIs(model.predict(None), before)
        model.detector.locate.assert_not_called()

    def test_archive_rejects_impossible_center_hits(self):
        with self.assertRaisesRegex(ValueError, "spot centers"):
            audit({"k": [4, 0, 0]}, {"images": {"k": [4, {}, 1, 2]}})

    def test_archive_rejects_incomplete_controls(self):
        with self.assertRaisesRegex(ValueError, "crease controls"):
            audit({"k": [4, 0, 0]}, {"images": {"k": [4, {"trace": [4, 2, 2]}, 1, 1]}})

    def test_paired_replay(self):
        report = run(Path(__file__).resolve().parents[1])
        for checks in report["controls"]["breakfast_box"].values():
            empty = checks["persistent_empty"]
            self.assertEqual(len(empty), 15)
            self.assertEqual(sum(hits > 0 for n, hits in empty.values()), 9)
            trace = checks["trace"]
            self.assertEqual(set(trace["changes"]), {"structural_anomalies/049"})
            before = checks["prior"]["structural_anomalies"]
            after = trace["metrics"]["structural_anomalies"]
            self.assertEqual(after["misses"], before["misses"] - 1)
            self.assertGreater(
                after["mean"],
                checks["extended"]["metrics"]["structural_anomalies"]["mean"],
            )
            self.assertGreater(after["dice"], before["dice"])
