import unittest

import numpy as np

from normal_parts.site_correspond import compare, embed, fit, patches


class CorrespondTests(unittest.TestCase):
    def test_order_and_excess(self):
        bank = np.float32([[[0], [0], [1], [1]]])
        query = np.float32([[[1], [0], [1], [0]], [[1], [1], [1], [0]]])
        x = compare(bank, query)
        np.testing.assert_array_equal(x, [[0, 0, 0], [0, 0.25, 0.25]])
        np.testing.assert_array_equal(x, compare(bank[:, ::-1], query[:, ::-1]))

    def test_patch_order_and_shape(self):
        im = np.zeros((80, 100, 3), "B")
        im[:, 50:] = 255
        row = patches(im, [(20, 40), (80, 40)], 8)
        self.assertEqual(row.shape, (2, 24, 24))
        self.assertEqual(row[0].mean(), 0)
        self.assertEqual(row[1].mean(), 1)

    def test_repeatable_embedding(self):
        x = np.random.default_rng(42).random((8, 4, 24, 24), dtype="f")
        a, b = [embed(fit(x, 7, steps=4), x) for _ in range(2)]
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(a).all())
        self.assertEqual(a.shape, (8, 4, 8))

    def test_stationary_sites_skip_appearance_fit(self):
        from unittest.mock import patch

        from normal_parts.peak_set import Population
        from normal_parts.site_correspond_gate import Inventory

        rows = np.tile([[4, 1, 1], [3, 12, 12], [0, 4, 8]], (10, 1, 1))
        images = np.zeros((10, 20, 20, 3), "B")
        with (
            patch(
                "normal_parts.site_correspond_gate.discover",
                return_value=Population(3, 2, 2, 1.1),
            ),
            patch(
                "normal_parts.site_correspond_gate.collect", return_value=(rows, None)
            ),
        ):
            inv, stats = Inventory.learn(images, images, 42)
        self.assertIsNone(inv)
        self.assertEqual(stats, ("stationary", 1.0))

    def test_guard_does_not_replace_when_individual_parts_are_unusual(self):
        from unittest.mock import patch

        from normal_parts.peak_set import Population
        from normal_parts.site_correspond_gate import Inventory

        im = np.zeros((20, 20, 3), "B")
        old = np.zeros((20, 20), bool)
        region = ~old
        model = Inventory(Population(3, 2, 2, 1.1), region, None, None, np.ones(3))
        rows = np.array([[[4, 1, 1], [3, 12, 12], [0, 4, 8]]])
        with (
            patch(
                "normal_parts.site_correspond_gate.collect", return_value=(rows, None)
            ),
            patch("normal_parts.site_correspond_gate.embed"),
            patch(
                "normal_parts.site_correspond_gate.compare",
                return_value=np.array([[2, 3, 1]]),
            ),
        ):
            count, matched, gap, guarded = model.options(im, old)
        self.assertIs(count, old)
        self.assertIs(matched, region)
        self.assertIs(gap, old)
        self.assertIs(guarded, old)
