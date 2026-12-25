import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.repeat_surface import (
    Frame,
    Layout,
    RepeatSurface,
    associations,
    denoiser,
    deviations,
    gaps,
    period,
)
from normal_parts.repeat_surface_results import METHODS, audit, verify


class TestRepeatSurface(unittest.TestCase):
    def test_pitch_follows_data(self):
        for pitch in (13, 21):
            x = np.cos(np.arange(120) * 2 * np.pi / pitch).reshape(-1, 1, 1)
            self.assertEqual(period([x], pitch + 6), pitch)
        self.assertIsNone(period([np.ones((120, 3, 3))], 30))
        self.assertIsNone(period([np.ones((10, 3, 3))], 30))

    def test_full_and_partial_shapes_rotate(self):
        layout = Layout(12, -16, -6, 16, {3: 20})
        f = Frame(np.array([30, 30]), np.array([1, 0]), np.array([0, 1]), 32, 36)
        g = Frame(f.center, f.across, -f.along, 32, 36)
        shape = (61, 61)
        selected = np.array([True, False, False])
        mask = layout.paint(shape, f, selected, full=True)
        self.assertTrue(mask[18, 32])
        self.assertFalse(mask[30, 32] or mask[18, 15])
        np.testing.assert_array_equal(
            np.rot90(mask, -1), layout.paint(shape, g, selected, full=True)
        )
        full = layout.paint(shape, f, np.ones(3, bool), full=True)
        self.assertTrue(full[18, 15] and full[10, 30])

    def test_gap_is_measured_across_the_interface(self):
        layout = Layout(12, -16, -6, 16, {2: 13})
        f = Frame(np.array([30, 30]), np.array([1, 0]), np.array([0, 1]), 32, 24)
        im = np.full((61, 61, 3), 200, np.uint8)
        self.assertFalse(next(gaps(layout, im, f)).any())
        im[28:33] = 0
        np.testing.assert_array_equal(next(gaps(layout, im, f)), np.full(4, 5))

    def test_pairing_requires_reciprocal_support(self):
        a, b, c = (3, 0), (3, 1), (3, 2)
        samples = [(a, b)] * 4 + [(b, c)] * 3 + [(a, c)] * 2 + [None]
        with patch("normal_parts.repeat_surface.attachment", side_effect=samples):
            self.assertEqual(associations(None, samples, samples), {(a, b)})

    def test_restoration_is_repeatable_and_keeps_rng(self):
        cells = np.random.default_rng(42).uniform(0, 255, (25, 72)).astype("f")
        state = torch.get_rng_state()
        a = deviations(denoiser(cells, 3), cells)
        b = deviations(denoiser(cells, 3), cells)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (25, 3, 8))
        torch.testing.assert_close(state, torch.get_rng_state())

    def test_selected_prediction_uses_pairing_decision(self):
        model = RepeatSurface(None, None)
        selected = np.zeros((4, 4), bool)
        model.masks = Mock(return_value={"edge": ~selected, "paired": selected})
        self.assertIs(model.predict(None), selected)

    def test_other_routes_unchanged(self):
        prior = Mock()
        prior.predict.return_value = np.eye(5, dtype=bool)
        self.assertIs(
            RepeatSurface(prior, None).predict(None), prior.predict.return_value
        )

    def test_reject_overwrite(self):
        masks = {k: [5, 2, 3] for k in METHODS}
        masks["restored"] = [5, 1, 2]
        with self.assertRaisesRegex(ValueError, "Invalid restoration"):
            audit(
                {
                    "gaps": [1, 1, 1, 1],
                    "pairs": [],
                    "layout": {
                        "pitch": 10,
                        "left": -14,
                        "split": 0,
                        "right": 15,
                        "heights": {"2": 10},
                    },
                    "limits": [5, 7],
                    "images": {"a": masks},
                },
                {"images": {"a": {"filled": masks["prior"]}}},
            )

    def test_source_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_repeat_surface_results.json").read_text()
        )
        name = "splicing_connectors"
        reports = verify(runs, root)[name]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            rows = runs[name][seed]["images"]
            self.assertEqual(len(rows), 312)
            for k, masks in rows.items():
                if k.startswith("logical_anomalies/"):
                    self.assertEqual(masks["prior"], masks["paired"])
            for group in ("combined", "logical_anomalies", "structural_anomalies"):
                self.assertTrue(report["paired"][group]["passed"])
            for m in ("dice", "mean"):
                self.assertGreater(
                    report["paired"]["structural_anomalies"][m],
                    report["prior"]["structural_anomalies"][m],
                )
