import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import live_relationships as rel


class RelationshipTests(unittest.TestCase):
    def setUp(self):
        self.images = np.zeros((8, 128, 256, 3), "B")
        self.empty = np.zeros((128, 256), bool)

    def test_skip_without_consistent_layout(self):
        self.assertIsNone(rel.fit_partners(self.images, self.images, 42))
        self.assertIsNone(rel.fit_materials(self.images, self.images, 42))

    def test_material_check_leaves_prior_untouched(self):
        region = np.ones((32, 64), bool)
        transition = Mock(return_value=self.empty)
        with (
            patch.object(rel.occupancy, "discover", return_value=region),
            patch.object(rel.occupancy, "fit", return_value=None),
            patch.object(rel.occupancy, "visible", return_value=region),
            patch.object(rel, "fit_boundary", return_value=transition),
        ):
            predict = rel.fit_materials(self.images, self.images, 42)
            prior = ~self.empty
            self.assertIs(predict(self.images[0], prior), prior)
            transition.assert_not_called()
            self.assertIs(predict(self.images[0], self.empty), self.empty)
            transition.assert_called_once()

    def test_missing_region_precedes_transition(self):
        region = np.ones((32, 64), bool)
        transition = Mock()
        with (
            patch.object(rel.occupancy, "discover", return_value=region),
            patch.object(rel.occupancy, "fit", return_value=None),
            patch.object(rel.occupancy, "visible", return_value=region) as view,
            patch.object(rel, "fit_boundary", return_value=transition),
        ):
            predict = rel.fit_materials(self.images, self.images, 7)
            view.return_value = ~region
            self.assertTrue(predict(self.images[0], self.empty).all())
            transition.assert_not_called()
