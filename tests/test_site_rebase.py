import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_rebase import Layout, render
from normal_parts.site_rebase_results import replace


class RebaseTests(unittest.TestCase):
    def test_learn_reference_and_measure_after_alignment(self):
        raw = np.array([[30.0, 30.0], [80.0, 80.0]])
        learned = np.array([[[84, 81], [33, 31]], [[82, 83], [35, 29]]], dtype=float)
        pop = SimpleNamespace(radius=10)
        with (
            patch("normal_parts.site_rebase.locate", return_value=learned),
            patch("normal_parts.site_rebase.fit_pose", return_value=(None, 1, None)),
            patch("normal_parts.site_rebase.learn", return_value=None) as fit,
            patch(
                "normal_parts.site_rebase.observation",
                side_effect=[(None, None, [1.0, 2.0]), (None, None, [1.5, 1.0])],
            ),
        ):
            model = Layout.learn([None, None], pop, raw, None, 42)
            np.testing.assert_array_equal(model.pose.centers, [[34, 30], [83, 82]])
            np.testing.assert_array_equal(fit.call_args.args[1], model.pose.centers)
            np.testing.assert_allclose(model.expected, [1.25, 1.5])

    def test_apply_scale_per_site(self):
        occ = SimpleNamespace(net=None, outline=lambda _, cnt: cnt)
        with patch("normal_parts.site_rebase.classify", side_effect=lambda _, x: x):
            np.testing.assert_allclose(
                render(occ, None, np.array([1.0, 2.0]), np.array([0.5, 2.0])),
                [2.0, 1.0],
            )

    def test_review_matches_archive(self):
        mask = np.array([True, False, False])
        new = np.array([True, True, False])
        layout = Layout(None, None, None, None, None)
        for previous in [mask, ~mask]:
            with patch.object(layout, "predict", return_value=new):
                updated = layout.refine(None, mask, previous)
            rows = {"a": [2, 1, 1]}
            old = {"original": {"learned": {"a": [2, 1, int(previous.sum())]}}}
            fresh = {"native": {"new_site": {"a": [2, 2, 2]}}}
            self.assertEqual(
                updated.sum(), replace(rows, old, fresh, "new_site")["a"][2]
            )

    def test_do_not_remove_or_add_alarms(self):
        mask = np.array([True, False])
        blank = mask & False
        layout = Layout(None, None, None, None, None)
        with patch.object(layout, "predict", return_value=blank):
            self.assertIs(layout.refine(None, mask, mask), mask)
            self.assertIs(layout.refine(None, blank, blank), blank)

    def test_reject_inconsistent_route(self):
        with self.assertRaises(ValueError):
            replace({}, None, {}, "new_site")
