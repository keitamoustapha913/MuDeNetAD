import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.live_composition_check import intrusion_rows
from normal_parts.span_intrusion import Intrusion, outline, peak


class SpanTests(unittest.TestCase):
    def test_padding_and_short_views(self):
        field = np.zeros((25, 30), "f")
        field[:3] = 1
        field[10:15, 10:15] = 0.95
        self.assertIsNone(peak(field[:10], 5))
        value, center = peak(field, 5)
        self.assertEqual(center, (12, 12))
        self.assertAlmostEqual(value, 0.95)
        self.assertIsNone(Intrusion.fit(None, 42))

    def test_only_connected_peak_in_odd_image(self):
        field = np.zeros((21, 35), "f")
        field[5:13, 4:13] = 1
        field[6:14, 24:32] = 1
        mask = outline((41, 95), 9, field, (8, 8))
        self.assertEqual(mask.shape, (41, 95))
        self.assertTrue(mask[16, 34])
        self.assertFalse(mask[:, 54:].any())
        self.assertIsNone(outline((41, 95), 9, field, (8, 18)))

    def test_rotation_and_existing_warning(self):
        image = np.zeros((90, 41, 3), "B")
        field = np.zeros((21, 35), "f")
        field[6:14, 6:14] = 1
        net = Intrusion(lambda _: field, 1, 5, 0.95)
        prior = np.zeros(image.shape[:2], bool)
        with patch(
            "normal_parts.span_intrusion.crop", return_value=(5, np.zeros((21, 35, 3)))
        ):
            mask = net.fill(image, prior)
            self.assertTrue(mask[30, 20])
            self.assertIs(net.fill(image, mask), mask)
            net.limit = 1
            self.assertIs(net.fill(image, prior), prior)

    def test_replay_preserves_misplaced_nonempty_predictions(self):
        rows = {"p": {"first": (10, [[0, 5]]), "second": (10, [[0, 0]])}}
        report = {"p": {"proposals": {"first": [10, 7, 9], "second": [10, 7, 9]}}}
        result = intrusion_rows(rows, report)["p"]
        self.assertEqual(result["first"][1][-1], [0, 5])
        self.assertEqual(result["second"][1][-1], [7, 9])
        report["p"]["proposals"]["first"][0] = 11
        with self.assertRaises(ValueError):
            intrusion_rows(rows, report)

    def test_context_is_deterministic_without_changing_global_state(self):
        import torch

        from normal_parts.span_intrusion import fit_noise

        patch = np.random.default_rng(42).integers(256, size=(42, 56, 3), dtype="B")
        state = torch.get_rng_state()

        def trained():
            return fit_noise([patch], 10, 42, context=True, copies=True, steps=2)(patch)

        a = trained()
        self.assertEqual(a.shape, patch.shape[:2])
        np.testing.assert_array_equal(a, trained())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_shift_control_counts_empty_predictions(self):
        from normal_parts.span_intrusion_check import shifted

        detector = Intrusion(lambda p: np.zeros(p.shape[:2], "f"), 0, 10, 0.5)
        rows = shifted(detector, [np.zeros((64, 64, 3), "B")])
        self.assertEqual(list(rows.values()), [[1, 0, 0.0]] * 3)
