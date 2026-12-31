import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import live_outline as outline


class OutlineTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((32, 32, 3), "B")
        self.empty = np.zeros((32, 32), bool)
        self.prior = self.empty.copy()
        self.prior[:8] = True

    def test_interruption_needs_empty_prior_and_margin_over_healthy_max(self):
        def measure(score):
            return [(score, None, None)]

        with (
            patch.object(outline.surround, "geometry", return_value=None),
            patch.object(
                outline.dominance,
                "measure",
                side_effect=[measure(n) for n in (10, 9, 11, 12)],
            ),
            patch.object(
                outline.dominance, "outlines", return_value=(self.prior, self.prior)
            ),
            patch.object(
                outline.dominance, "interruption", return_value=self.prior
            ) as found,
        ):
            check = outline.fit_outline([self.image], [self.image], 42)
            self.assertIs(check(self.image, self.prior), self.prior)
            self.assertIs(check(self.image, self.empty), self.empty)
            self.assertIs(check(self.image, self.empty), self.prior)
            found.assert_called_once()

    def test_reflection_requires_existing_outline(self):
        with (
            patch.object(outline.ridge, "peak", return_value=(1, None)) as peak,
            patch.object(outline.reflect, "differences", return_value=None),
            patch.object(outline.reflect, "totals", return_value=np.ones(6)),
        ):
            check = outline.fit_reflection([self.image], [], [self.empty], [], None)
            self.assertIs(check(self.image, self.empty, self.empty), self.empty)
            peak.assert_called_once()

    def test_oversized_reflection_declined(self):
        with (
            patch.object(outline.ridge, "peak", return_value=(1, None)),
            patch.object(outline.reflect, "differences", return_value=None),
            patch.object(outline.reflect, "totals", return_value=np.ones(6)),
            patch.object(
                outline.reflect, "color", return_value=(2, self.prior, ~self.empty)
            ),
        ):
            check = outline.fit_reflection([self.image], [], [self.empty], [], None)
            self.assertIs(check(self.image, self.empty, self.prior), self.prior)

    def test_openings_abstain_without_examples(self):
        self.assertIsNone(outline.fit_aperture([], [], None, 42))
