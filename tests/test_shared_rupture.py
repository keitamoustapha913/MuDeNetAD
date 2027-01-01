import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.shared_latch import Patch
from normal_parts.shared_rupture import Rupture, gap


class RuptureTest(unittest.TestCase):
    def setUp(self):
        pair = SimpleNamespace(
            scale=80, level=100, points=lambda image: np.array([[30, 40]])
        )
        self.latch = SimpleNamespace(
            pitch=30, edge=105, pair=pair, casing=SimpleNamespace(extent=25)
        )
        self.image = np.zeros((320, 640, 3), "B")
        self.prior = np.zeros((320, 640), bool)
        self.good = Patch(
            np.array([120, 160]), np.eye(2), 100, np.full((201, 121), 180.0)
        )
        self.other = Patch(
            np.array([480, 160]), -np.eye(2), 100, self.good.field.copy()
        )

    def test_interior_gap_ignores_edges(self):
        self.other.field[:55] = 0
        self.other.field[93:98] = 0
        self.other.field[103:110] = 0
        self.assertEqual(gap(self.other, self.latch), 7)

    @patch("normal_parts.shared_rupture.patches")
    def test_healthy_limit_and_outline(self, views):
        self.other.field[96:99] = 0
        views.side_effect = [[self.good], [self.other]]
        model = Rupture.learn(self.latch, [self.image], [self.image])
        self.assertEqual(model.limit, 3)
        views.side_effect = None
        views.return_value = [self.good, self.other]
        self.other.field[96:99] = 180
        self.other.field[90:110, 86:105] = 0
        local = model.options(self.image, self.prior)
        self.assertIs(local["complete"], local["local"])
        self.assertTrue(local["complete"][160, 450])
        self.assertFalse(local["complete"][160, 480])
        self.other.field[100:108] = 0
        split = model.options(self.image, self.prior)
        self.assertIs(split["complete"], split["whole"])
        self.assertTrue(split["complete"][160, 480])
        self.assertFalse(split["complete"][160, 120])

    @patch("normal_parts.shared_rupture.patches")
    def test_require_distinct_partner(self, views):
        model = Rupture(self.latch, [self.good], 3)
        views.return_value = [self.good, self.good]
        self.assertIs(model.options(self.image, self.prior)["complete"], self.prior)
        views.return_value = [self.good]
        self.assertIs(model.options(self.image, self.prior)["complete"], self.prior)

    def test_existing_prediction_preserved(self):
        self.prior[5, 5] = True
        self.assertIs(
            Rupture(self.latch, [], 0).options(self.image, self.prior)["complete"],
            self.prior,
        )

    def test_no_model_without_examples(self):
        self.assertIsNone(Rupture.learn(None, [], []))
        self.assertIsNone(Rupture.learn(self.latch, [], []))
