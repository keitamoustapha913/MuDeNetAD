import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.endpoint_context import EndpointContext, use_endpoint
from normal_parts.endpoint_context_results import verify


class EndpointTests(unittest.TestCase):
    def test_require_normal_evidence(self):
        self.assertIsNone(EndpointContext.learn(None, []))
        self.assertIsNone(EndpointContext.learn(Mock(radius=20), []))

    def test_allow_only_confident_inventory_replacement(self):
        self.assertTrue(use_endpoint(False, False, False))
        self.assertTrue(use_endpoint(True, True, True))
        self.assertFalse(use_endpoint(True, True, False))
        self.assertFalse(use_endpoint(True, False, True))

    def test_keep_existing_surface(self):
        old = np.eye(5, dtype=bool)
        blank = np.zeros_like(old)
        model = EndpointContext(Mock(), None, 0, 0, 0)
        with patch.object(
            model, "masks", return_value={"context": ~old, "confident": ~old}
        ):
            self.assertIs(model.refine(None, old, blank), old)
            self.assertTrue(np.array_equal(model.refine(None, old, old), ~old))

    def test_audit(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_endpoint_context_results.json").read_text()
        )
        for report in verify(runs, root)["screw_bag"].values():
            old, new = report["prior"], report["resolved"]
            self.assertEqual(old["logical_anomalies"], new["logical_anomalies"])
            self.assertEqual(old["clean"], new["clean"])
            self.assertGreater(
                new["structural_anomalies"]["dice"], old["structural_anomalies"]["dice"]
            )
            self.assertLess(
                new["structural_anomalies"]["misses"],
                old["structural_anomalies"]["misses"],
            )
        runs["screw_bag"]["42"]["typical"] = float("nan")
        with self.assertRaisesRegex(ValueError, "calibration"):
            verify(runs, root)
