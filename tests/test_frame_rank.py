import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.frame_rank import FrameRank, view
from normal_parts.relative import RelativeMotion


class FrameRankTests(unittest.TestCase):
    def setUp(self):
        motion = RelativeMotion()
        motion.region = np.zeros((24, 32), bool)
        motion.region[8:16, 11:21] = True
        motion.half = np.array([16, 12])
        motion.radius = 6
        self.motion = motion
        self.image = np.zeros((64, 80, 3), np.uint8)
        self.image[20:44, 24:56] = 200

    def test_interior_hidden_before_resizing(self):
        p = (40, 32)
        original = view(self.image, p, self.motion)
        self.image[28:36, 35:45] = 33
        np.testing.assert_array_equal(view(self.image, p, self.motion), original)
        self.image[20:26, 26:36] = 88
        self.assertFalse(np.array_equal(view(self.image, p, self.motion), original))

    def test_training_local_rng_and_following_frame(self):
        before = torch.random.get_rng_state()
        images = np.stack([self.image] * 12)
        poses = np.tile([40, 32], (12, 1))
        model = FrameRank.learn(images, poses, self.motion, 42, steps=40)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        points = [(40, 32), (46, 32)]
        self.assertEqual(model.scores(self.image, points, self.motion).argmax(), 0)
        self.assertEqual(
            model.scores(np.roll(self.image, 6, axis=1), points, self.motion).argmax(),
            1,
        )
        self.motion.region[:] = True
        self.assertIsNone(FrameRank.learn(images, poses, self.motion, 7))

    def test_competing_relative_and_whole_predictions(self):
        r = self.motion
        r.limit = 1.0
        r.masks = [r.region]
        r.evaluate = Mock(return_value=(2.0, (40, 32)))
        r.ranker = Mock()
        r.ranker.scores.return_value = [2.0, 1.0]
        p = (46, 32)
        self.assertIsNotNone(r.predict(self.image, p, 0))
        r.ranker.scores.assert_not_called()
        self.assertIsNone(r.predict(self.image, p, 0, whole_candidate=True))
        for scores in ([1.0, 2.0], [1.0, 1.0]):
            r.ranker.scores.return_value = scores
            self.assertIsNotNone(r.predict(self.image, p, 0, whole_candidate=True))

    def test_bottle_refits_and_controlled_displacements(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_relationship_benchmark_results.json").read_text()
        )
        archive = json.loads(
            (root / "normal_parts_frame_rank_results.json").read_text()
        )
        self.assertEqual(
            archive["options"],
            {**baseline["options"], "learn_rings": True, "rank_frames": True},
        )
        self.assertEqual(summarize(archive["runs"]), archive["summary"])
        for seed in ("42", "7"):
            old = baseline["runs"]["juice_bottle"][seed]
            new = archive["runs"]["juice_bottle"][seed]
            self.assertEqual(new["counts"].keys(), old["counts"].keys())
            changed = {k for k, v in new["counts"].items() if v != old["counts"][k]}
            self.assertEqual(changed, {"logical_anomalies/053"})
            self.assertEqual(
                new["results"]["structural_anomalies"],
                old["results"]["structural_anomalies"],
            )
            for metric in ("dice", "macro_anomaly_dice"):
                self.assertGreater(
                    new["results"]["logical_anomalies"][metric],
                    old["results"]["logical_anomalies"][metric],
                )
            controls = archive["controls"][seed]["2"]
            self.assertEqual(sum(r["trials"] for r in controls.values()), 3284)
            for record in controls.values():
                self.assertEqual(record["rank_correct"], record["trials"])
                self.assertEqual(record["rank_outside_correct"], record["outside"])
                self.assertEqual(record["template_outside_correct"], record["outside"])
