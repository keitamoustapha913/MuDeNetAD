import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.component_context_check import expected as original
from normal_parts.logical_scan_results import summarize
from normal_parts.mobile_context import MobileContext
from normal_parts.surface_context import SurfaceContext
from normal_parts.surface_context_check import expected


class SurfaceTests(unittest.TestCase):
    def test_passthrough(self):
        prior = Mock()
        prior.predict.return_value = np.eye(5, dtype=bool)
        with patch(
            "normal_parts.surface_context.ComponentContext.learn", return_value=prior
        ):
            model = SurfaceContext.learn(None, None)
        self.assertIs(model.predict(None), prior.predict.return_value)
        self.assertIsNone(model.color)
        self.assertIsNone(model.texture)

    def test_shared_landmarks_and_exclusive_corrections(self):
        prior = Mock()
        prior.predictor = Mock(spec=MobileContext)
        logic = Mock()
        prior.predictor.logical = logic
        logic.detector.radius = 4
        train = np.zeros((3, 48, 96, 3), np.uint8)
        val = train[:1]
        with (
            patch(
                "normal_parts.surface_context.ComponentContext.learn",
                return_value=prior,
            ),
            patch("normal_parts.surface_context.ConditionalColor.learn") as color,
            patch("normal_parts.surface_context.ColorCorruption.learn") as support,
            patch("normal_parts.surface_context.WeakTexture.learn") as texture,
        ):
            model = SurfaceContext.learn(train, val, 7)
        texture.assert_called_once_with(train, val, logic.base.region, 4, 7)
        prior.predict.return_value = np.eye(4, dtype=bool)
        self.assertIs(model.predict(None), color.return_value.refine.return_value)
        color.return_value.refine.assert_called_once_with(
            None, prior.predict.return_value, support.return_value
        )
        texture.return_value.refine.assert_not_called()
        prior.predict.return_value = np.zeros((4, 4), bool)
        self.assertIs(model.predict(None), texture.return_value.refine.return_value)
        color.return_value.refine.assert_called_once()

    def test_five_product_counts(self):
        root = Path(__file__).resolve().parents[1]
        archive = json.loads(
            (root / "normal_parts_surface_context_results.json").read_text()
        )
        previous = original(root)
        fresh = expected(root)
        self.assertEqual(archive.keys(), fresh.keys())
        self.assertEqual(len(fresh), 5)
        for product, pairs in fresh.items():
            self.assertEqual(archive[product].keys(), {"42", "7"})
            for seed, rows in pairs.items():
                current = summarize(rows)
                self.assertEqual(
                    archive[product][seed], {"images": len(rows), "report": current}
                )
                if product != "screw_bag":
                    self.assertEqual(rows, previous[product][seed])
                    continue
                old = summarize(previous[product][seed])
                for metric in ("dice", "mean"):
                    self.assertGreater(
                        current["structural_anomalies"][metric],
                        old["structural_anomalies"][metric],
                    )
                self.assertEqual(current["clean"], old["clean"])
                self.assertLess(
                    current["structural_anomalies"]["misses"],
                    old["structural_anomalies"]["misses"],
                )
