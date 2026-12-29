import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_overlay import Overlay, confirm, reconcile


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.tile = np.zeros((96, 96, 3), np.uint8)
        self.field = np.zeros((48, 48), np.float32)
        self.field[5:9, 10:21] = 2

    def test_reverse_rotations_before_combining(self):
        fields = np.stack([np.rot90(self.field, i) for i in range(1, 4)])
        with patch("normal_parts.site_overlay.film_scores", return_value=fields):
            np.testing.assert_array_equal(
                confirm(None, self.tile, self.field, 80), self.field
            )
            fields[1] = 0
            np.testing.assert_array_equal(
                confirm(None, self.tile, self.field, 80), self.field * 0.75
            )

    def test_weak_initial_response_skips_extra_views(self):
        with patch("normal_parts.site_overlay.film_scores") as score:
            self.assertIsNone(confirm(None, self.tile, self.field, 88))
            score.assert_not_called()

    def test_only_replace_a_majority_match(self):
        prior = self.field > 0
        proposal = prior.copy()
        proposal[:7] = False
        self.assertIs(reconcile(prior, proposal), prior)
        proposal[6:7, 10:21] = True
        self.assertIs(reconcile(prior, proposal), proposal)
        self.assertIs(reconcile(prior & False, proposal), proposal)

    def test_unreliable_location_skips_scoring(self):
        locations = Mock()
        locations.accepts.return_value = np.array([False])
        crowd = Mock()
        crowd.detector.locate.return_value = ([10, 20], [10, 20], [3, 1])
        prior = self.field > 0
        self.assertIs(
            Overlay(None, locations, 0).predict(crowd, self.tile, prior), prior
        )
