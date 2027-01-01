import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.shared_additions import Additions, Inspector, regions, residual, tiles


class TestAdditions(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 80, 3), "B")
        self.image[12:22, 12:22, 2] = 200
        self.r = np.s_[5:75, 5:75]
        self.parts = SimpleNamespace(
            threshold=55, typical=100, body=np.zeros((17, 17), "f")
        )
        self.parts.body[6:11, 6:11] = 200
        self.model = Additions([self.r], None, None, 25, self.parts, 30)
        self.prior = np.zeros((80, 80), bool)
        self.prior[10:20, 10:22] = True

    def test_trim_narrow_bridges_and_ignore_small_island(self):
        mask = np.zeros((80, 80), bool)
        mask[10:60, 10:60] = True
        mask[58:78, 35] = True
        mask[62:70, 65:75] = True
        layout = SimpleNamespace(labels=np.zeros(mask.shape), inside=mask, count=1)
        boxes = regions(layout, mask.shape)
        self.assertEqual(boxes, [np.s_[11:59, 11:59]])
        self.assertEqual(tiles(self.image, boxes).shape, (1, 64, 64, 3))
        layout.count = 2
        self.assertEqual(regions(layout, mask.shape), [])

    def test_remove_best_matching_shape(self):
        self.image[42:49, 42:51, 1] = 150
        area, r, hull, ratio = residual(self.model, self.image)
        self.assertGreater(area, 45)
        self.assertGreater(ratio, 0.8)
        self.assertTrue(hull[40, 40])
        self.assertFalse(hull[10, 10])
        self.assertEqual(r, self.r)

    def test_network_must_leave_an_intact_item(self):
        field = np.zeros((70, 70), "f")
        field[7:17, 7:17] = 1
        self.model.rank = lambda im: (100, self.r, field)
        self.assertIs(self.model.options(self.image, self.prior)["network"], self.prior)
        self.image[35:45, 35:45, 2] = 200
        out = self.model.options(self.image, self.prior)["network"]
        self.assertTrue(out[15, 15])
        self.assertFalse(out[36, 36])
        self.assertEqual(self.prior.sum(), 120)

    @patch("normal_parts.shared_additions.residual")
    def test_reject_large_inventory_warning_replacement(self, measure):
        hull = np.zeros((70, 70), bool)
        hull[30:35, 30:50] = True
        self.model.rank = lambda im: (0, self.r, hull)
        measure.return_value = (90, self.r, hull, 0.9)
        out = self.model.options(self.image, self.prior)
        self.assertTrue(out["complete"][37, 40])
        self.assertFalse(out["complete"][15, 15])
        large = np.ones_like(self.prior)
        self.assertIs(self.model.options(self.image, large)["complete"], large)
        measure.return_value = (90, self.r, hull, 0.6)
        self.assertIs(
            self.model.options(self.image, self.prior)["complete"], self.prior
        )

    def test_fallback(self):
        self.assertIsNone(Additions.learn(None, None, [], [], 42))
        base = SimpleNamespace(predict=lambda im: self.prior)
        self.assertIs(Inspector(base, None).predict(self.image), self.prior)

    @patch("normal_parts.shared_additions.residual")
    def test_round_remnant_does_not_replace_a_count_alarm(self, measure):
        hull = np.zeros((70, 70), bool)
        hull[30:40, 30:40] = True
        self.model.rank = lambda im: (0, self.r, hull)
        measure.return_value = (90, self.r, hull, 0.9)
        out = self.model.options(self.image, self.prior)
        self.assertIs(out["complete"], self.prior)
        self.assertFalse(out["unguarded"][15, 15])

    @patch("normal_parts.shared_additions.residual")
    def test_recover_separate_elongated_piece(self, measure):
        hull = np.zeros((70, 70), bool)
        hull[7:17, 7:17] = True
        self.model.rank = lambda im: (0, self.r, hull)
        measure.return_value = (100, self.r, hull, 1.0)
        self.image[42:47, 30:50, 2] = 220
        out = self.model.options(self.image, self.prior)
        self.assertTrue(out["complete"][43, 40])
        self.assertFalse(out["complete"][15, 15])
