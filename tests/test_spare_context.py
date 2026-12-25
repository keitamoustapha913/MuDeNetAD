import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.logical_scan_results import summarize
from normal_parts.spare_context import SpareContext
from normal_parts.spare_context_check import expected
from normal_parts.surface_context_check import expected as original


class SpareTests(unittest.TestCase):
    def test_nonmobile_pass_through(self):
        prior = Mock()
        prior.predict.return_value = np.eye(5, dtype=bool)
        with patch(
            "normal_parts.spare_context.SurfaceContext.learn", return_value=prior
        ):
            model = SpareContext.learn(None, None)
        self.assertIs(model.predict(None), prior.predict.return_value)
        self.assertIsNone(model.scaled)
        self.assertIsNone(model.residual)

    def test_order(self):
        prior, scaled, residual = Mock(), Mock(), Mock()
        model = SpareContext(prior, scaled, residual)
        empty = np.zeros((7, 7), bool)
        area = np.eye(7, dtype=bool)
        prior.predict.return_value = area
        self.assertIs(model.predict(None), area)
        scaled.refine.assert_not_called()
        prior.predict.return_value = empty
        scaled.refine.return_value = area
        self.assertIs(model.predict(None), area)
        residual.refine.assert_not_called()
        scaled.refine.return_value = empty
        residual.refine.return_value = area
        self.assertIs(model.predict(None), area)
        residual.refine.assert_called_once()

    def test_all_fits(self):
        root = Path(__file__).resolve().parents[1]
        archive = json.loads(
            (root / "normal_parts_spare_context_results.json").read_text()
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
                old = previous[product][seed]
                if product != "screw_bag":
                    self.assertEqual(rows, old)
                    continue
                changed = {k for k in rows if rows[k] != old[k]}
                self.assertEqual(len(changed), 2 if seed == "42" else 3)
                for k in changed:
                    self.assertTrue(k.startswith("structural_anomalies/"))
                    self.assertEqual(old[k][2], 0)
                    self.assertGreater(rows[k][1], 0)
