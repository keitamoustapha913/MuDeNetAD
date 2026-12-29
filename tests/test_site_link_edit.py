import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts import site_link_edit as edit
from normal_parts.site_set_route import link_routes


class LinkEditTest(unittest.TestCase):
    def setUp(self):
        self.boxes = [(0, 10, 10, 20), (40, 20, 10, 10)]
        self.measure = (
            np.zeros((50, 30), bool),
            np.array([12, 25]),
            np.array([9, 11, 15]),
        )
        self.rows = edit.describe(self.boxes, self.measure)[None]

    def test_features_use_only_visible_context(self):
        other = self.rows.copy()
        other[0, [0, 2, 4]] += 10
        x, y = edit.features(self.rows, True)
        changed, _ = edit.features(other, True)
        np.testing.assert_array_equal(x[0, 0], changed[0, 0])
        np.testing.assert_array_equal(y[0], [[20, 2, 18], [10, 5, 5]])
        other[:, 4:] = self.rows[:, 4:]
        np.testing.assert_array_equal(
            edit.features(self.rows, False)[0], edit.features(other, False)[0]
        )

    def test_lower_edge_changes_without_marking_attachment(self):
        bridge = SimpleNamespace(depth=10, width=2)
        predicted = np.array([[10, 2, 6, 7, 9], [10, 0, 0, 0, 0]], float)
        args = bridge, (50, 50), self.boxes, self.measure, predicted
        all_edges = edit.outline(*args, bounded=False)
        limited = edit.outline(*args)
        self.assertTrue(all_edges[11, 5])
        self.assertFalse(limited[11, 5])
        self.assertTrue(limited[27, 5])
        self.assertFalse(limited[:, 40:].any())

    def test_training_is_repeatable_and_isolated(self):
        rows = np.repeat(self.rows, 10, axis=0)
        state = torch.get_rng_state()
        for partner in (True, False):
            a = edit.fit(rows, 42, partner=partner, steps=4)
            b = edit.fit(rows, 42, partner=partner, steps=4)
            p = edit.predict(a, rows)
            self.assertTrue(np.isfinite(p).all())
            np.testing.assert_array_equal(p, edit.predict(b, rows))
        torch.testing.assert_close(state, torch.get_rng_state())

    def test_route_priority_and_decline(self):
        records = {42: {"shape": 1, ("context", 0.25): 2}}
        result = link_routes(records, {42: {"base": 3}, 7: {"base": 4}})
        self.assertEqual(result[42]["base"], 2)
        self.assertEqual(result[7]["base"], 4)
        self.assertEqual(link_routes({}, {}), {})

    def test_refine_preserves_other_sources(self):
        from unittest.mock import Mock

        model = edit.SupportPrediction([])
        prior = np.eye(3, dtype=bool)
        bridge = Mock()
        bridge.options.return_value = {"type": prior[::-1]}
        self.assertIs(model.refine(bridge, None, prior), prior)
        bridge.options.return_value = {"missing": prior}
        self.assertIs(model.refine(bridge, None, prior), prior)
        replacement = ~prior
        bridge.options.side_effect = [{"type": prior.copy()}, {"type": replacement}]
        self.assertIs(model.refine(bridge, None, prior), replacement)

    def test_archived_refinement_preserves_damage_and_healthy_counts(self):
        from pathlib import Path

        from normal_parts.site_inventory_audit import load

        root = Path(__file__).resolve().parents[1]
        previous = load(root / "site_wire_profile_counts.csv")
        current = load(root / "site_link_edit_counts.csv")
        for seed in (42, 7):
            a, b = previous[seed], current[seed]
            self.assertEqual(a.keys(), b.keys())
            self.assertEqual(len(b), 312)
            for name, (area, overlap, predicted) in b.items():
                self.assertEqual(area, a[name][0])
                self.assertLessEqual(overlap, min(area, predicted))
                if not name.startswith("logical_anomalies/"):
                    self.assertEqual(a[name], b[name])

            def scores(records):
                rows = [
                    v for k, v in records.items() if k.startswith("logical_anomalies/")
                ]
                t, h, p = np.array(rows).T
                return np.array([2 * h.sum() / (t + p).sum(), np.mean(2 * h / (t + p))])

            self.assertTrue((scores(b) > scores(a)).all())
