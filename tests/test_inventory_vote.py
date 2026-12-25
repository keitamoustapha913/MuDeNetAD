import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.inventory_vote import VoteDetector, accepts, majority
from normal_parts.inventory_vote_results import audit


class InventoryVoteTests(unittest.TestCase):
    def test_overlap_not_union(self):
        a, b, c = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 1]], bool)
        np.testing.assert_array_equal(majority([a, b, c]), [1, 1, 0, 0])
        self.assertIsNone(majority([a, None, c]))

    def test_weak_signal_and_majority(self):
        for raw, rotated in ((True, False), (False, True), (True, True)):
            self.assertTrue(accepts(raw, rotated, False, [False, True, True]))
            self.assertFalse(accepts(raw, rotated, False, [False, True, False]))
            self.assertFalse(accepts(raw, rotated, True, [True] * 3))
        self.assertFalse(accepts(False, False, False, [True] * 3))

    def test_fallback_and_new_alarm(self):
        base, net, space = Mock(), Mock(), Mock()
        base.inventory.detector.locate.return_value = (
            [[1, 1], [2, 2], [3, 3]],
            [1, -1, -2],
        )
        base.inventory.scan.limits = [0, 0, 0, 8]
        base.inventory.minimum = 5
        net.votes.return_value = [True, False, True]
        space.predict.return_value = np.eye(10, dtype=bool)
        im = np.zeros((10, 10, 3), np.uint8)
        m = VoteDetector(base, net, space)
        for signal in ((7, 6), (10, 4)):
            base.inventory.evaluate.return_value = signal
            self.assertIs(m.predict(im), base.predict.return_value)
        net.votes.assert_not_called()
        for signal in (None, (10, 6)):
            base.inventory.evaluate.return_value = signal
            self.assertIs(m.predict(im), space.predict.return_value)
        self.assertIs(VoteDetector(base, None).predict(im), base.predict.return_value)

    def test_replay_votes(self):
        rows = {"good/000": [0, 0, 0], "logical_anomalies/001": [5, 1, 2]}
        ref = {
            "minimum": 3,
            "radius": 2,
            "limits": [0, 0, 0, 5, 6],
            "images": {
                "good/000": [0, None],
                "logical_anomalies/001": [5, [7, 4, [5, 4, 5]]],
            },
        }
        study = {
            "areas": [10, 20, 20],
            "region": 20,
            "fit": [[1, 2, 5, 3]] * 3,
            "images": {
                "good/000": None,
                "logical_anomalies/001": [False, [[7, 4], [4, 3], [6, 2]], [5, 4, 5]],
            },
        }
        added = audit(rows, ref, study)["added"]
        self.assertFalse(added["first"])
        self.assertFalse(added["unanimous"])
        self.assertEqual(added["majority"], {"logical_anomalies/001": [5, 4, 5]})
        study["images"]["logical_anomalies/001"] = None
        with self.assertRaises(ValueError):
            audit(rows, ref, study)

    def test_eight_fit_replay(self):
        from pathlib import Path

        from normal_parts.inventory_vote_results import run

        root = Path(__file__).resolve().parents[1]
        result = run(root)
        self.assertEqual(len(result["products"]), 5)
        for pairs in result["products"].values():
            self.assertEqual(set(pairs), {"42", "7"})
            for scores in pairs.values():
                for group in ("logical_anomalies", "structural_anomalies", "combined"):
                    self.assertTrue(scores[group]["passed"])
        studies = result["mobile_only"]
        self.assertEqual(len(studies), 8)
        for seed, study in studies.items():
            summary = study["summary"]
            with self.subTest(seed=seed):
                if seed in ("42", "7"):
                    self.assertFalse(study["added"]["majority"])
                for key in ("structural", "clean"):
                    self.assertEqual(summary["majority"][key], summary["prior"][key])
                for key, (t, h, p) in study["added"]["majority"].items():
                    self.assertTrue(key.startswith("logical_anomalies/"))
                    self.assertGreater(2 * h / (t + p), 0.97)
        self.assertEqual(studies["11"]["summary"]["prior"]["logical"], 3)
        self.assertEqual(studies["11"]["summary"]["majority"]["logical"], 11)
        self.assertEqual(
            studies["37"]["unsupported_prior"], ["structural_anomalies/056"]
        )
