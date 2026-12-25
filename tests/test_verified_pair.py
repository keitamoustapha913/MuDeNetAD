import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.logical_scan_results import summarize
from normal_parts.pair_confirmation import confirmed, decide, fit
from normal_parts.spare_context_check import expected
from normal_parts.verified_pair import VerifiedPair
from normal_parts.verified_pair_results import replay, verify


class PairTests(unittest.TestCase):
    def test_require_matched_source_and_intact_length(self):
        flags = {"normal": True, "strong": True, "valid": False, "ordinary": True}
        self.assertTrue(confirmed(flags))
        self.assertEqual(decide(flags, True, False, False), "keep")
        self.assertEqual(decide(flags, True, True, False), "remove")
        flags["ordinary"] = False
        self.assertEqual(decide(flags, True, True, False), "keep")
        flags.update(normal=False, strong=False)
        self.assertEqual(decide(flags, False, False, True), "keep")

    def test_insufficient_reliable_pairs(self):
        model = Mock(expected=np.array([50, 80]), tolerance=5)
        model.relation.accepts.return_value = np.ones(25, bool)
        self.assertIsNone(fit(np.full((25, 2), 20), np.zeros((25, 2, 8)), model, 42))

    def test_no_change_on_other_routes(self):
        prior = Mock()
        prior.predict.return_value = np.eye(3, dtype=bool)
        with patch("normal_parts.verified_pair.SpareContext.learn", return_value=prior):
            model = VerifiedPair.learn(None, None)
        self.assertIsNone(model.check)
        self.assertIs(model.predict(None), prior.predict.return_value)

    def test_decision_is_independent_of_overlap(self):
        flags = {"normal": False, "strong": True, "valid": False, "ordinary": True}
        row = {
            "flags": flags,
            "matched": False,
            "candidate": [15, 0, 20],
            "result": [15, 0, 20],
        }
        base = {"a": [15, 0, 0]}
        self.assertEqual(replay({"a": row}, base)["full"]["a"], row["candidate"])
        row["result"] = base["a"]
        with self.assertRaisesRegex(ValueError, "integrated"):
            replay({"a": row}, base)

    def test_integrated(self):
        root = Path(__file__).resolve().parents[1]
        previous = expected(root)
        archive = json.loads(
            (root / "normal_parts_verified_pair_results.json").read_text()
        )
        rows = verify(archive, root)
        self.assertEqual(len(rows), 5)
        for product, pairs in rows.items():
            self.assertEqual(pairs.keys(), {"42", "7"})
            for seed, images in pairs.items():
                old = previous[product][seed]
                if product != "screw_bag":
                    self.assertEqual(old, images)
                    continue
                before = summarize(old)
                after = summarize(images)
                self.assertEqual(after["logical_anomalies"]["misses"], 5)
                for category in (
                    "logical_anomalies",
                    "structural_anomalies",
                    "combined",
                ):
                    self.assertGreater(
                        after[category]["dice"], before[category]["dice"]
                    )
                self.assertLessEqual(after["clean"], before["clean"])
                self.assertEqual(after["structural_anomalies"]["misses"], 9)
