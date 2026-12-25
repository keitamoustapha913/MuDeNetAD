import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.consensus_results import expected
from normal_parts.patch_agreement import context, damaged, patches, refine
from normal_parts.patch_agreement_results import audit


class PatchTests(unittest.TestCase):
    def test_query_not_in_context_including_border(self):
        data = torch.randn(2, 8, 7, 6)
        for i in [0, 19, 55, 56, 110, 111]:
            idx = torch.tensor([i])
            before = context(data, idx, True)
            data.view(-1, 6)[i] += 12
            torch.testing.assert_close(context(data, idx, True), before)
            hidden = context(data, idx, False)
            torch.testing.assert_close(hidden[:, :-2], before[:, :-2])
            self.assertTrue((hidden[:, -2:] == 0).all())

    def test_synthetic_target_grid(self):
        image = np.full((191, 224, 3), 120, np.uint8)
        altered, roi, label = damaged(image, np.random.default_rng(42))
        self.assertTrue((image == 120).all())
        self.assertTrue((altered != image).any())
        self.assertEqual(patches(altered)[roi].shape[:2], label.shape)
        self.assertGreater(label.max(), 0)

    def test_coarse_detection_and_fine_support(self):
        raw = np.full((16, 16), -1.0, dtype="f")
        raw[1, 1] = raw[8, 10] = 2.0
        wide = np.zeros_like(raw)
        wide[8, 8] = 1.0
        self.assertFalse(refine(raw, wide, 1.0))
        masks = refine(raw, wide, 0.5)
        self.assertTrue(masks["peak"][8, 8])
        self.assertFalse(masks["positive"][8, 8])
        self.assertTrue(masks["positive"][8, 10])
        self.assertFalse(masks["positive"][1, 1])

    def test_archive(self):
        root = Path(__file__).resolve().parents[1]
        rows, _ = expected(root)
        data = json.loads(
            (root / "normal_parts_patch_agreement_results.json").read_text()
        )
        self.assertEqual(data.keys(), rows.keys())
        for name, pairs in rows.items():
            self.assertEqual(data[name].keys(), pairs.keys())
            for seed, base in pairs.items():
                record = data[name][seed]
                reports = audit(record, base)
                self.assertEqual(record["report"], reports["average_positive"])
                if name in {"breakfast_box", "splicing_connectors"}:
                    current = record["report"]["structural_anomalies"]
                    for mode in ("prior", "average_7"):
                        previous = reports[mode]["structural_anomalies"]
                        self.assertGreater(current["mean"], previous["mean"])
                        self.assertGreater(current["dice"], previous["dice"])
