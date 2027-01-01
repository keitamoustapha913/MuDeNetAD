import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts import shared_territories as t


class TerritoryTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        self.inside = np.ones_like(self.labels, bool)
        self.mass = np.array([[0.0, 0.3, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])

    def test_empty_slot_marks_only_interior(self):
        self.inside[1] = False
        m = t.paint(self.labels, self.inside, self.mass, np.array([0.0, 1.0]), (2, 4))
        np.testing.assert_array_equal(m, [[1, 1, 0, 0], [0, 0, 0, 0]])

    def test_partial_and_surplus_show_material(self):
        m = t.paint(self.labels, self.inside, self.mass, np.array([0.3, 2.0]), (2, 4))
        np.testing.assert_array_equal(m, self.mass > 0)
        expanded = t.paint(
            self.labels, self.inside, self.mass, np.array([0.3, 2.0]), (2, 4), False
        )
        self.assertEqual(expanded.sum(), 6)

    def test_regular_quantities_remain_clear(self):
        self.assertFalse(
            t.paint(
                self.labels, self.inside, self.mass, np.array([0.85, 1.15]), (2, 4)
            ).any()
        )

    def test_unstable_groups_abstain(self):
        self.assertTrue(t.steady(np.array([0.98, 1.02])))
        self.assertFalse(t.steady(np.array([0.7, 1.3])))
        self.assertFalse(t.steady(np.r_[np.ones(100), 0.0]))

    def test_nonrectangular_arrangement(self):
        z = np.zeros((4, 1, 96, 96), "f")
        for y, x in [(18, 25), (47, 71), (75, 30)]:
            z[:, :, y - 11 : y + 11, x - 11 : x + 11] = 1
        reg = next(t.regions(z))
        labels, cores, c = t.cells(reg)
        self.assertEqual(len(c), 3)
        self.assertEqual(len(np.unique(labels)), 3)
        self.assertTrue(cores.any())
        self.assertEqual(labels[36, 50], labels[10, 50])
        self.assertNotEqual(labels[36, 50], labels[150, 60])

    def test_learn_color_without_coordinates(self):
        lab = np.tile(np.arange(2).repeat(12), (12, 1))
        images = np.zeros((12, 12, 24, 3), "B")
        for i, im in enumerate(images):
            for j in (0, 12):
                im[i % 3 * 4 : i % 3 * 4 + 4, j + i % 3 * 4 : j + i % 3 * 4 + 4] = [
                    30,
                    50,
                    220,
                ]
        weights = t.invfit(images, lab, 2)
        self.assertEqual(weights[0], 0)
        counts = t.totals(weights[t.quantize(images[0])], lab, 2)
        self.assertTrue(t.steady(counts))
        self.assertIsNone(t.invfit(np.zeros_like(images), lab, 2))

    def test_inactive_detector_uses_previous_mask(self):
        p, d = Mock(), Mock()
        p.predict.return_value = self.inside
        d.options.return_value = []
        np.testing.assert_array_equal(
            t.Inspector(None, p, d).predict(None), self.inside
        )

    def test_active_detector_retains_color_warning(self):
        layout, d = Mock(), Mock()
        layout.predict.return_value = self.labels == 0
        d.options.return_value = [("network", self.labels == 1)]
        self.assertTrue(t.Inspector(layout, None, d).predict(None).all())

    def test_empty_input_is_inactive(self):
        self.assertIsNone(t.Territories.learn(None, [], []))
