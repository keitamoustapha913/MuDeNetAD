import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_thread_confidence as scoring


class TestConfidence(unittest.TestCase):
    def test_weak_section_lowers_continuity(self):
        field = torch.full((1, 1, 25, 129), 10.0)
        field[:, :, :, 50:65] = -10
        with patch.object(
            scoring.site_strand, "patch", return_value=(np.zeros((1, 25, 129)),)
        ):
            scores = scoring.evidence(
                None, np.zeros((2, 4)), np.array([1.0, 0.0]), lambda x: field
            )
        self.assertGreater(scores[1, 0], 0.7)
        self.assertLess(scores[2, 0], 0.01)
        np.testing.assert_array_equal(scores[:, 1], 0)

    def test_preserve_existing_warning(self):
        prior = np.eye(2, dtype=bool)
        for mask in scoring.options(None, None, None, None, prior):
            self.assertIs(mask, prior)

    def test_priority_and_fallback(self):
        prior = np.zeros((2, 2), bool)
        first = np.eye(2, dtype=bool)
        second = ~first
        with (
            patch.object(
                scoring,
                "evidence",
                return_value=np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.9]]),
            ),
            patch.object(
                scoring.site_thread, "trace", side_effect=lambda lines, i, *args: i
            ),
            patch.object(
                scoring.site_strand,
                "options",
                side_effect=lambda *args: ([first, second][args[-1]],),
            ),
        ):
            for limit, expected in [(0.8, first), (1.0, second)]:
                masks = scoring.review(
                    None, None, [limit, 0, 0.8], None, prior, None, None
                )
                self.assertIs(masks[-1], expected)
                self.assertIs(masks[1], prior)

    def test_calibration_takes_separate_maxima(self):
        with (
            patch.object(scoring.site_thread, "segments", return_value=np.ones((1, 4))),
            patch.object(scoring.site_thread, "describe"),
            patch.object(scoring.site_thread, "paired"),
            patch.object(
                scoring,
                "evidence",
                side_effect=[np.array([[2], [1], [0]]), np.array([[1], [0.5], [0.4]])],
            ),
        ):
            result = scoring.calibrate([None, None], {7: (None,) * 5}, {7: None})
        np.testing.assert_allclose(result[7], [2, 1, 0.4])

    def test_no_segments_counts_as_miss(self):
        with patch.object(
            scoring.site_thread, "segments", return_value=np.empty((0, 4))
        ):
            scores = scoring.insertion_scores(
                [np.zeros((160, 160, 3), "B")],
                {7: (None,) * 4 + (0.0,)},
                {7: None},
                {7: None},
                np.random.default_rng(23),
            )
        np.testing.assert_array_equal(scores[7], np.zeros((1, 5)))
