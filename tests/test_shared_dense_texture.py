import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.shared_dense_texture import calibrated, describe, dim_scores, warnings
from normal_parts.shared_rhythm import Pattern


def pattern(score=1):
    return Pattern(7, score, np.array([25.0, 25.0]), np.eye(2), np.arange(-5, 6))


class TextureTests(unittest.TestCase):
    def test_constant_surface_has_no_contrast(self):
        image = np.full((50, 50, 3), 80, "B")
        self.assertEqual(describe(image, pattern()), (7, 80.0, 0.0))

    def test_training_is_independent_of_test_values(self):
        x = [(7, 150, 30)] * 10 + [(7, 30, 6)]
        a = dim_scores(x, 10, 42)
        b = dim_scores(x + [(5, 0, 0)], 10, 42)
        np.testing.assert_allclose(a, b[:-1], atol=1e-5)
        self.assertGreater(a[-1], a[0])

    def test_spacing_uses_validation_max_and_no_dim_examples(self):
        rows = [([pattern(s)], []) for s in [1, 2, 3, 4]]
        results = dict(warnings(rows, 1, 2, 42))
        self.assertEqual(list(results), ["spacing"])
        self.assertEqual(list(results["spacing"]), [1])

    @patch("normal_parts.shared_dense_texture.dim_scores")
    def test_dim_calibration_excludes_test_and_keeps_offsets(self, score):
        score.return_value = np.array([1.0, 4.0, 4.0, 5.0, 8.0])
        a, b = pattern(), pattern()
        sample = (a, (7, 100, 10))
        rows = [
            ([], [sample]),
            ([], [sample]),
            ([], []),
            ([], [sample]),
            ([], [sample, (b, (7, 20, 2))]),
        ]
        results = dict(warnings(rows, 1, 2, 7))
        self.assertFalse(results["frequent"])
        self.assertEqual(list(results["all"]), [2])
        self.assertIs(results["all"][2], b)

    @patch("normal_parts.shared_dense_texture.dim_scores")
    def test_spacing_specific_limit_requires_contrast_confirmation(self, score):
        # Healthy group, held photo of another frequency, three tests, dim copies.
        score.return_value = np.array([1.0, 10.0, 4.0, 5.0, 12.0, 5.0, 12.0])
        rows = [
            ([], [(pattern(), f)])
            for f in [(7, 100, 20), (6, 30, 1), (7, 40, 5), (7, 40, 21), (9, 20, 1)]
        ]
        raw, local, verified = calibrated(rows, 1, 2, [], 42)
        self.assertEqual(list(raw), [2])
        self.assertEqual(sorted(local), [0, 1])
        self.assertEqual(list(verified), [0])
        x, n, _ = score.call_args.args
        self.assertEqual(n, 1)
        self.assertEqual(x[-2], [7, 75, 15])

    def test_missing_healthy_patterns_skip_dimming(self):
        self.assertEqual(calibrated([([], []), ([], [])], 1, 1, [], 42), ({}, {}, {}))
