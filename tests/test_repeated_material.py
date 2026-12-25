import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.repeated_material import Material, RepeatedMaterial, match, novelty
from normal_parts.repeated_material_results import audit, verify


class TestRepeatedMaterial(unittest.TestCase):
    def test_other_routes_unchanged(self):
        prior = Mock()
        prior.predict.return_value = np.eye(4, dtype=bool)
        self.assertIs(
            RepeatedMaterial(prior, None).predict(None), prior.predict.return_value
        )

    def test_match_preserves_position_at_border(self):
        template = np.zeros((7, 7), dtype="f")
        template[2:5, 1:6] = 1
        mask = np.zeros((12, 14), bool)
        mask[:3, -5:] = 1
        score, expected = match(mask, [template.T.copy(), template])
        self.assertAlmostEqual(score, 1, places=5)
        np.testing.assert_array_equal(expected, mask)

    def test_rare_colors_must_be_connected(self):
        image = np.zeros((12, 12, 3), "uint8")
        image[1:4, 1:4] = 255
        image[8, 8] = 255
        dist = np.zeros(32768)
        dist[-1] = 1
        self.assertEqual(novelty(dist, image).sum(), 9)

    def test_invalid_overlap(self):
        with self.assertRaisesRegex(ValueError, "Invalid counts"):
            audit(
                {
                    "images": {"a": {"prior": [1, 1, 1], "material": [1, 2, 2]}},
                    "limit": 0,
                    "shape": [10, 0.5, 0.7],
                },
                {"images": {"a": [1, 1, 1]}},
            )

    @patch("normal_parts.repeated_material.field")
    def test_visible_component_does_not_hide_erasure(self, field):
        mass = Mock()
        mass.assignments = {"learned": Mock(labels=np.ones((20, 20), "uint8"))}
        mass.frame.estimate.return_value = (0, 0)
        model = Material(None, mass, 20, [], 0.7, 0.8, np.zeros(32768, bool), 0)
        im = np.zeros((20, 20, 3), "uint8")
        prior = np.ones((20, 20), bool)
        field.return_value = np.eye(20)
        with patch(
            "normal_parts.repeated_material.registered",
            return_value=np.eye(20, dtype=bool),
        ):
            np.testing.assert_array_equal(model.refine(im, prior, Mock()), np.eye(20))
        self.assertFalse(model.refine(im, prior).any())
        field.return_value = np.zeros((20, 20))
        self.assertIs(model.refine(im, prior), prior)
        field.return_value = np.ones((20, 20))
        self.assertIs(model.refine(im, prior), prior)

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_repeated_material_results.json").read_text()
        )
        for pairs in verify(runs, root).values():
            for report in pairs.values():
                new, old = report["material"], report["prior"]
                for key in ("dice", "mean"):
                    self.assertGreater(
                        new["structural_anomalies"][key],
                        old["structural_anomalies"][key],
                    )
                self.assertTrue(new["combined"]["passed"])
                self.assertTrue(new["logical_anomalies"]["passed"])
                self.assertEqual(new["logical_anomalies"]["misses"], 0)
                self.assertEqual(new["clean"], 0)
