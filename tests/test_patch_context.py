import unittest

import numpy as np
import torch

from patch_context import PatchContext, neighborhood, validation_peaks
from patch_context_audit import accept, compare


class PatchTests(unittest.TestCase):
    def test_border_has_no_wrap(self):
        bank = torch.zeros(1, 5, 6, 3)
        bank[0, -1, -1] = 255
        first = torch.tensor([0])
        patch = neighborhood(
            bank, first, first, first, torch.tensor([[-1, -1], [9, 9]])
        )
        torch.testing.assert_close(
            patch[0], torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        )

    def test_site_control_ignores_neighbors_and_seed_repeats(self):
        bank = np.random.default_rng(42).integers(
            256, size=(4, 24, 24, 3), dtype=np.uint8
        )
        altered = bank[0].copy()
        altered[10, 12] = 0
        for context in [False, True]:
            model = PatchContext(bank, 7, context, steps=2)
            score = model.score(bank[0], (12, 12))
            self.assertEqual(
                score, PatchContext(bank, 7, context, steps=2).score(bank[0], (12, 12))
            )
            self.assertEqual(score != model.score(altered, (12, 12)), context)

    def test_validation_peaks_leave_out_self(self):
        fields = np.zeros((3, 12, 12), dtype="f")
        fields[:, 2, 2] = [100, 100, 100]
        fields[0, 9, 9] = 30
        self.assertEqual(validation_peaks(fields), [(9, 9), (2, 2), (2, 2)])

    def test_calibration_and_coverage(self):
        scores = {
            "valid": [0, 2],
            "test": {"structural_anomalies/a": 2, "logical_anomalies/b": 3},
        }
        self.assertEqual(accept(scores, 1), {"logical_anomalies/b"})
        with self.assertRaises(ValueError):
            accept({"valid": [0, np.nan], "test": {}}, 1)
        fine = {
            "good/0": [0, 0, 0],
            "structural_anomalies/a": [1, 1, 1],
            "logical_anomalies/b": [2, 2, 2],
        }
        run = {
            "areas": {
                "good/0": 0,
                "structural_anomalies/a": 1,
                "logical_anomalies/b": 2,
            },
            "scores": {f"{i}_{j}": scores for i in [7, 42] for j in [0, 1]},
        }
        self.assertEqual(
            compare(
                {
                    "good/0": [0, 0, 0],
                    "structural_anomalies/a": [1, 0, 1],
                    "logical_anomalies/b": [2, 0, 0],
                },
                fine,
                run,
            )["1.0_both_1"]["fallback"],
            ["logical_anomalies/b"],
        )
        run["areas"]["structural_anomalies/a"] = 0
        with self.assertRaises(ValueError):
            compare(fine, fine, run)

    def test_existing_alarm_review(self):
        from unittest.mock import Mock

        from patch_context import ContextReview

        model = ContextReview.__new__(ContextReview)
        model.detector = Mock()
        field = np.zeros((16, 16), dtype="f")
        field[5:9, 5:9] = 30
        model.detector.field.return_value = field
        model.detector.scale = np.ones_like(field)
        model.detector.limit = 5
        verifier = Mock()
        verifier.score.return_value = 3
        model.models = [(verifier, 2), (verifier, 1)]
        image = np.zeros((64, 64, 3), dtype="uint8")
        base = np.zeros((64, 64), bool)
        self.assertIs(model.review(image, base), base)
        model.detector.field.assert_not_called()
        base[0, 0] = True
        self.assertTrue(model.review(image, base)[24, 24])
        verifier.score.return_value = 2
        self.assertIs(model.review(image, base), base)
        with self.assertRaises(ValueError):
            model.review(image, base.astype("uint8"))
