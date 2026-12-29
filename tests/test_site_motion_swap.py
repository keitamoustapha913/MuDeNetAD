import unittest

import numpy as np
import torch

from normal_parts import site_motion_swap as swap
from normal_parts import site_motion_swap_check as check


class TestSwap(unittest.TestCase):
    def setUp(self):
        scene = np.eye(3, dtype="f")[np.arange(60) % 3]
        self.data = np.stack([scene, scene, np.full_like(scene, 0.5)], 1)

    def test_selects_compatible_signal_and_ignores_constant(self):
        state = torch.get_rng_state()
        head = swap.fit(self.data, self.data[:6], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(head(self.data).any())
        self.assertEqual(
            check.exchanges(head, self.data[:6]), [(0, 6, 24, 24), (0, 6, 0, 24)]
        )

    def test_weight_sharing_across_local_slots(self):
        model = swap.Compatibility(3)
        data = torch.from_numpy(self.data)
        pred = model(data[:, 0], data[:, 1:])
        torch.testing.assert_close(pred.flip(1), model(data[:, 0], data[:, 1:].flip(1)))

    def test_threshold_uses_validation(self):
        val = self.data[:6].copy()
        val[:, 1] = np.roll(val[:, 1], 1, axis=0)
        head = swap.fit(self.data, val, 7, steps=50)
        self.assertFalse(head(val).any())

    def test_preserve_displacement_alarms(self):
        class Early:
            def predict(self, image, link_check):
                return np.ones((3, 4)), ["relative_shift_1"]

        masks = check.compare(Early(), None, {})
        self.assertEqual(set(masks), set(check.METHODS))
        self.assertTrue(all(m.all() for m in masks.values()))

    def test_reuse_only_identical_local_decisions(self):
        class Detector:
            calls = 0
            context = type(
                "Context", (), {"selected": torch.tensor([[False], [True], [False]])}
            )()

            def predict(self, image, link_check):
                self.calls += 1
                bits = link_check(image, np.array([True, False, True]))
                return bits[None, 1:].astype("f"), []

        detector = Detector()
        masks = check.compare(
            detector,
            self.data[0],
            {
                "swap": lambda x: np.array([[False, False, True]]),
                "shuffled": lambda x: np.array([[False, True, False]]),
            },
        )
        self.assertEqual(detector.calls, 3)
        np.testing.assert_array_equal(masks["swap"], masks["reconstruction"])
        self.assertFalse(masks["disabled"].any())
        self.assertFalse(masks["predictable"].any())
        np.testing.assert_array_equal(masks["shuffled"], [[True, False]])

    def test_existing_paths_are_preserved(self):
        results = check.extend(None, {s: {"combined": s} for s in (7, 42)})
        for s in results:
            self.assertEqual(results[s], dict.fromkeys(check.METHODS, s))

    def test_complete_route_checks_each_method_against_recount(self):
        from unittest.mock import patch

        from normal_parts import site_set_route as router

        rows = [(True, False, 0, 0, 0), (False, True, 3, 4, 2), (False, False, 2, 1, 1)]
        results = {s: {"swap": rows, "disabled": rows} for s in (42, 7)}
        with (
            patch.object(
                router,
                "reference_counts",
                return_value=np.array([[1, 0, 0], [0, 1, 4], [0, 0, 1]]),
            ),
            patch("builtins.print"),
        ):
            router.report_covered({"demo": results}, ("swap", "disabled"))
            results[7]["disabled"] = rows[::-1]
            with self.assertRaises(ValueError):
                router.report_covered({"demo": results}, ("swap", "disabled"))

    def test_bad_intersection_is_rejected(self):
        from normal_parts import site_set_route as router

        for overlap in (-1, 3):
            with self.assertRaises(ValueError):
                router.verified([(False, False, 2, 4, overlap)], np.array([[0, 0, 4]]))

    def test_structural_records_do_not_enter_logical_subset(self):
        from pathlib import Path

        from normal_parts.site_stable_cells_check import records

        a = np.ones((1, 2, 2), bool)
        self.assertEqual(
            records(a, a, [Path("structural_anomalies/x.png")]),
            [(False, False, 4, 4, 4)],
        )

    def test_pooled_combined_includes_healthy_alarms_once(self):
        from normal_parts import site_set_route as router

        rows = [(True, False, 2, 0, 0), (False, True, 4, 4, 4), (False, False, 0, 6, 0)]
        result = router.breakdown(rows)
        self.assertEqual(result["logical"]["pooled"], 80)
        self.assertEqual(result["combined"]["pooled"], 50)
        self.assertEqual(result["structural"]["misses"], 1)
        self.assertEqual(result["combined"]["extra_pixels"], 2)
        self.assertEqual(result["combined"]["missing_pixels"], 6)
