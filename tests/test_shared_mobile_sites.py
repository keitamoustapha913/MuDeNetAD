import unittest

import numpy as np
import torch

from normal_parts.shared_free_inventory import texture
from normal_parts.shared_mobile_sites import (
    Sites,
    align,
    amounts,
    discover,
    matching_iou,
    objects,
    partition,
    route,
)


class MobileTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((32, 64), "B")
        self.x[8:14, 8:14] = 200
        self.x[18:24, 42:48] = 220
        self.ids = (np.indices(self.x.shape)[1] >= 32).astype(int)

    def test_require_stable_repeated_foreground(self):
        x = self.x
        self.assertEqual(discover([x] * 5, [x] * 4)[1:], (2, 5, 4, True))
        self.assertFalse(discover([x] * 5, [x * 0] * 4)[-1])
        self.assertFalse(discover([x[:, :32]] * 5, [x[:, :32]] * 4)[-1])
        self.assertEqual(len(objects(x * 0)[0]), 0)

    def test_matching_is_independent_of_detection_order(self):
        a = np.array([[5.0, 3.0], [20.0, 50.0], [13.0, 80.0]])
        b = a[[1, 2, 0]] + [1, 2]
        centers, orders = align(np.stack([a, b]))
        np.testing.assert_allclose(centers, a + [0.5, 1.0])
        np.testing.assert_array_equal(orders[1], [2, 0, 1])

    def test_equal_totals_different_placement(self):
        a = self.x
        model = Sites([a] * 4, [a] * 2, self.ids, 50)
        self.assertTrue(model.active)
        self.assertFalse(model.predict(np.roll(a, 4, axis=0)).any())
        b = a.copy()
        b[:, :32] = 0
        b[8:14, 40:46] = 200
        self.assertEqual(np.count_nonzero(a), np.count_nonzero(b))
        self.assertEqual(len(objects(a)[0]), len(objects(b)[0]))
        expected = model.predict(b)
        self.assertTrue(expected[:, :32].all())
        self.assertTrue(expected[10, 41])
        self.assertFalse(expected[1, 60])

    def test_calibration_and_empty_sites(self):
        a = self.x
        np.testing.assert_array_equal(amounts(a > 0, self.ids), [36, 36])
        model = Sites([a] * 4, [a * 0] * 2, self.ids, 50)
        self.assertFalse(model.active)
        self.assertFalse(model.predict(a * 0).any())

    def test_assignment_repeatable(self):
        x = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
        y = torch.tensor([0, 1])
        state = torch.get_rng_state()
        one = partition(x, y, 2, 7, steps=3)
        two = partition(x, y, 2, 7, steps=3)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        torch.testing.assert_close(one(x), two(x))

    def test_texture_keeps_only_eligible_area(self):
        x = np.stack([np.full_like(self.x, v, dtype="f") for v in (6, 110, 50, 45)])
        self.assertFalse(texture(x, self.ids, 100)[1].any())
        np.testing.assert_array_equal(texture(x, self.ids, 120)[1], self.ids > 0)

    def test_priority_uses_training_consistency(self):
        empty = self.x > 255
        first = self.x > 210
        second = self.x > 0
        self.assertIs(route(empty, first, second, mobile=True, consistent=True), empty)
        self.assertIs(route(empty, first, second, mobile=False, consistent=True), first)
        self.assertIs(
            route(empty, first, second, mobile=False, consistent=False), second
        )
        self.assertIs(route(empty, first, empty, mobile=False, consistent=False), first)

    def test_site_matching_ignores_arbitrary_names(self):
        np.testing.assert_array_equal(matching_iou(self.ids, 1 - self.ids, 2), 1)
        shifted = np.roll(self.ids, 3, axis=1)
        self.assertTrue((matching_iou(self.ids, shifted, 2) < 1).all())
