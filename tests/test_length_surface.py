import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.length_surface import (
    LengthSurface,
    decisions,
    length_only,
    novelty,
    palette,
)
from normal_parts.length_surface_results import METHODS, audit, verify


class TestLengthSurface(unittest.TestCase):
    def test_require_exact_length_mask(self):
        before = np.eye(4, dtype=bool)
        zero = np.zeros_like(before)
        result = {"extended": zero, "ranked": before, "length": before}
        self.assertTrue(length_only(before, result))
        self.assertFalse(length_only(~before, result))
        for name in ("ranked", "extended"):
            self.assertFalse(length_only(before, {**result, name: ~before}))

    def test_color_support(self):
        image = np.zeros((24, 32, 3), np.uint8)
        mask = np.ones(image.shape[:2], bool)
        self.assertIsNone(palette([image], [~mask]))
        tree = palette([image], [mask])
        self.assertEqual(novelty(tree, image, mask)["quartile"], 0)
        image[:, :, 2] = 37
        self.assertEqual(novelty(tree, image, mask)["quartile"], 37)
        self.assertEqual(novelty(tree, image, ~mask)["mean"], 0)

    def test_preserve_other_routes_and_ties(self):
        before = np.eye(5, dtype=bool)
        prior = Mock()
        prior.predict.return_value = before
        np.testing.assert_array_equal(LengthSurface(prior).predict(None), before)
        out = decisions(
            before, ~before, {"mean": 2, "quartile": 1}, {"mean": 1, "quartile": 1}
        )
        np.testing.assert_array_equal(out["mean"], ~before)
        np.testing.assert_array_equal(out["quartile"], before)

    def test_unsupported_change(self):
        row = {key: [8, 2, 4] for key in METHODS}
        row["quartile"] = [8, 3, 6]
        prior = {"images": {"a": {"either": row["prior"]}}}
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            audit(
                {
                    "images": {"a": row},
                    "limits": {"finish": 1, "mean": 1, "quartile": 1},
                    "evidence": {},
                },
                prior,
                {"a": {}},
            )

    def test_full_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_length_surface_results.json").read_text()
        )
        reports = verify(runs, root)["screw_bag"]
        self.assertEqual(reports.keys(), {"42", "7"})
        for seed, report in reports.items():
            rows = runs["screw_bag"][seed]["images"]
            self.assertEqual(len(rows), 341)
            for k, masks in rows.items():
                if not k.startswith("structural_anomalies/"):
                    self.assertEqual(masks["prior"], masks["quartile"])
            for metric in ("dice", "mean"):
                self.assertGreater(
                    report["quartile"]["structural_anomalies"][metric],
                    report["prior"]["structural_anomalies"][metric],
                )
