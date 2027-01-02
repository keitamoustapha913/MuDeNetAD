import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.shared_occupancy_net import (
    Inspector,
    Occupancy,
    features,
    fill,
    teacher,
)


class OccupancyTests(unittest.TestCase):
    def test_features_ignore_constant_shift_without_saturation(self):
        image = np.random.default_rng(42).integers(10, 160, (48, 56), dtype="B")
        np.testing.assert_allclose(
            features(image, image), features(image + 50, image), atol=2e-6
        )

    def test_hollow_object_is_occupied(self):
        edge = np.zeros((30, 30), bool)
        edge[5:25, 5:25] = True
        edge[7:23, 7:23] = False
        filled = fill(edge, 3)
        self.assertTrue(filled[14, 14])
        self.assertFalse(filled[0, 0])

    def test_brightness_alone_is_insufficient(self):
        g = np.full((48, 56), 200, "B")
        r = Mock(
            reference=np.zeros_like(g), area=np.ones_like(g, bool), cut=40, width=5
        )
        self.assertFalse(teacher(g, r, 30).any())
        g[12:30, 18:36] = 20
        self.assertTrue(teacher(g, r, 30)[20, 25])

    def test_abstain_when_empty_or_full(self):
        prior = np.ones((32, 32), bool)
        image = np.zeros((32, 32, 3), "B")
        previous = prior.copy()
        previous[0] = False
        review = Mock()
        review.options.return_value = {"frame": prior.copy(), "joint": previous}
        obj = Occupancy(review, 40, Mock())
        for mask in (prior, ~prior):
            with patch.object(obj, "masks", return_value={"joint": mask}):
                self.assertIs(obj.options(image, prior)["joint"], previous)

    def test_unrelated_warning_bypasses_network(self):
        prior = np.zeros((32, 32), bool)
        review = Mock()
        review.options.return_value = {"frame": prior, "joint": prior}
        base = Mock()
        base.predict.return_value = prior
        obj = Occupancy(review, 40, Mock())
        self.assertIs(Inspector(base, obj).predict(None), prior)
        obj.net.assert_not_called()
