from unittest import TestCase
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from normal_parts.curved_trace import path
from normal_parts.pivot_trace import pivot
from normal_parts.slender_insert import slender
from normal_parts.trace_inspector import SupportedTraceInspector, TraceInspector
from normal_parts.trace_results import replay


class TraceTests(TestCase):
    def test_dim_and_short_traces_abstain(self):
        view = np.zeros((48, 64, 3), np.uint8)
        for end in (12, 25):
            cv.line(view, (12, 24), (end, 24), (180, 180, 180), 2)
            strength, trace = path(view, 43, 50)
            self.assertEqual(strength, 0)
            self.assertEqual(len(trace), 0)

    def test_follow_deflection(self):
        view = np.zeros((48, 64, 3), np.uint8)
        cv.polylines(
            view, [np.int32([[12, 24], [25, 24], [40, 34]])], False, (160, 160, 160), 2
        )
        strength, trace = path(view, 43, 50)
        self.assertGreater(strength, 3)
        self.assertGreater(trace[-1, 1], 31)

    def test_synthetic_targets_cover_original_and_shifted_extension(self):
        view = np.zeros((48, 64, 3), np.uint8)
        view[23:26, 12:44] = 180
        bent, target = pivot(view, 43, np.random.default_rng(42), True)
        self.assertGreater(target[24, 42], 0)
        self.assertTrue(bent[:20].any() or bent[29:].any())
        self.assertTrue(np.all((target >= 0) & (target <= 1)))
        crop = np.zeros((64, 64, 3), np.uint8)
        x, m = slender(crop, np.random.default_rng(7))
        self.assertGreater(m.sum(), 0)
        self.assertGreater(x[m > 0].mean(), 0)

    def test_other_routes_leave_previous_predictions_untouched(self):
        prior = Mock(outline=None)
        with patch(
            "normal_parts.trace_inspector.OutlineInspector.learn", return_value=prior
        ):
            model = TraceInspector.learn([], [], 7)
        self.assertIs(model.predict(None), prior.predict.return_value)

    def setUp(self):
        self.model = TraceInspector(Mock(), Mock(), Mock(), Mock(), Mock())
        self.empty = np.zeros((10, 10), bool)
        self.previous = np.eye(10, dtype=bool)
        self.model.prior.predict.return_value = self.previous
        self.model.prior.outline.shape.limits = {"area": 20}
        self.model.slender.masks.return_value = {}
        self.model.curve.masks.return_value = {}
        self.model.detector.joint.surface.masks.return_value = {"global": self.empty}
        self.model.detector.axial.masks.return_value = {}

    def test_narrow_texture_requires_both_scales_to_overlap(self):
        first = self.empty.copy()
        first[:3] = True
        other = ~first
        self.model.slender.masks.return_value = {"3_2": first, "7_-2": other}
        self.assertIs(self.model.predict(None), self.previous)
        self.model.slender.masks.return_value = {"3_2": first, "7_-2": first}
        self.assertIs(self.model.predict(None), first)

    def test_surface_requires_spatial_confirmation(self):
        self.model.detector.joint.surface.masks.return_value = {"global": self.previous}
        self.model.prior.outline.network.masks.return_value = {"11_0": ~self.previous}
        self.assertFalse(self.model.predict(None).any())
        self.model.prior.outline.network.masks.return_value = {"11_0": self.previous}
        self.assertIs(self.model.predict(None), self.previous)

    def test_either_classifier_can_confirm(self):
        self.model.detector.axial.masks.return_value = {"core_1.0": self.previous}
        self.model.curve.profile.masks.return_value = {}
        self.model.pivot.masks.return_value = {}
        self.assertFalse(self.model.predict(None).any())
        self.model.curve.profile.masks.return_value = {"prefix_all_2": self.previous}
        self.assertIs(self.model.predict(None), self.previous)
        self.model.curve.profile.masks.return_value = {}
        self.model.pivot.masks.return_value = {"wide_1.0": self.previous}
        self.assertIs(self.model.predict(None), self.previous)

    def test_replay_checks_all_records(self):
        prior = {"x": [5, 1, 3]}
        empty = {"images": {"x": [5, {}]}}
        curve = {"images": {"x": [5, {"2_0.75_3": [4, 5]}]}}
        self.assertEqual(
            replay(prior, 10, empty, curve, *[empty] * 5), {"x": [5, 4, 5]}
        )
        with self.assertRaises(ValueError):
            replay(prior, 10, empty, curve, *[empty] * 4, {"images": {}})

    def test_omission_includes_false_alarms_on_good_photos(self):
        from normal_parts.trace_audit import omission

        stats = omission(
            {
                "structural_anomalies/a": [10, 10, 10],
                "structural_anomalies/b": [10, 5, 5],
                "good/c": [0, 0, 2],
                "logical_anomalies/d": [10, 0, 0],
            }
        )
        self.assertEqual(stats["photos"], 2)
        self.assertEqual(stats["below_or_equal"], 1)
        self.assertAlmostEqual(stats["minimum"], 1000 / 17)
        self.assertAlmostEqual(stats["maximum"], 2000 / 22)

    def test_limit_growth_keeps_fallback_when_weak_pixels_dominate(self):
        model = SupportedTraceInspector(**vars(self.model))
        strong = self.empty.copy()
        strong[:2] = True
        broad = self.empty.copy()
        broad[:5] = True
        model.slender.masks.return_value = {"3_2": strong, "7_-2": broad}
        self.assertIs(self.model.predict(None), broad)
        self.assertIs(model.predict(None), self.previous)
        broad[4] = False
        self.assertIs(model.predict(None), broad)

    def test_limit_extent_rejects_large_core_even_with_stable_growth(self):
        from normal_parts.trace_inspector import LocalTraceInspector

        model = LocalTraceInspector(**vars(self.model))
        strong = self.empty.copy()
        strong[:6] = True
        broad = self.empty.copy()
        broad[:5] = True
        model.slender.masks.return_value = {"3_2": strong, "7_-2": broad}
        self.assertIs(model.predict(None), self.previous)
        model.prior.outline.shape.limits["area"] = 30
        self.assertIs(model.predict(None), broad)
