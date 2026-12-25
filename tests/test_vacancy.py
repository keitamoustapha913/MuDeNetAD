import unittest
from unittest.mock import Mock

import numpy as np

from localization_metrics import BIN
from normal_parts.shared_inventory import SharedInventory
from normal_parts.vacancy import Vacancy, connected, ownership


class VacancyTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-4:5:2, -4:5:2]
        self.coords = np.dstack([x, y])
        self.region = np.ones((5, 5), bool)
        self.model = Vacancy(
            Mock(), Mock(), [self.region] * 2, self.coords, np.ones(2), 0.5, 0.75
        )
        self.row = np.array([[15.0, 10.0, 1.0], [2.0, 2.0, 0.1], [12.0, 14.0, 0.05]])
        self.image = np.zeros((20, 20, 3), "uint8")

    def test_selects_nearest_island(self):
        field = np.zeros((5, 5))
        self.assertIsNone(connected(field, 0.5, self.coords))
        field[0, :] = 0.99
        field[2, 2] = 0.6
        mask = connected(field, 0.5, self.coords)
        self.assertTrue(mask[2, 2])
        self.assertEqual(mask.sum(), 1)

    def test_ownership_permutation_and_ties(self):
        visible = np.array([[15, 10], [5, 18]])
        first = ownership((20, 20), [5, 10], visible)
        np.testing.assert_array_equal(
            first, ownership((20, 20), [5, 10], visible[::-1])
        )
        self.assertFalse(first[10, 10])
        self.assertTrue(first[10, 9])
        self.assertFalse(first[17, 5])

    def test_exactly_one_missing_and_weak_appearance(self):
        self.model.observe = Mock(return_value=([5, 10], self.region, 0.75))
        self.assertIsNone(self.model.predict(self.image, self.row))
        self.model.observe.return_value = ([5, 10], self.region, 0.74)
        self.assertIsNotNone(self.model.predict(self.image, self.row))
        for scores in [[0, 0, 0], [1, 1, 0], [1, 1, 1]]:
            self.row[:, 2] = scores
            self.assertIsNone(self.model.predict(self.image, self.row))
        self.assertEqual(self.model.observe.call_count, 2)

    def test_refine_preserves_scores_and_never_adds_pixels(self):
        self.model.observe = Mock(return_value=(np.array([5, 10]), self.region, 0.1))
        score = np.zeros((20, 20), "f")
        score[:, 14:] = 0.96
        self.assertIsNone(self.model.refine(self.image, self.row, score))
        score[:, 2:7] = 0.95
        refined = self.model.refine(self.image, self.row, score)
        self.assertTrue((refined <= score).all())
        np.testing.assert_array_equal(np.rint(refined * 255) >= BIN, score == 0.95)
        self.assertGreater(refined[10, 15], 0)

    def test_ambiguous_peak_inventory_abstains(self):
        rows = np.zeros((8, 3, 3))
        self.assertIsNone(Vacancy.learn(None, None, rows, rows, 3, 42))

    def test_only_underfill_is_refined_and_relations_can_be_disabled(self):
        shared = SharedInventory.__new__(SharedInventory)
        shared.vacancy = self.model
        shared.model = Mock()
        shared.model.locate.return_value = self.row[:, :2], self.row[:, 2]
        score = np.ones((20, 20), "f")
        shared.primary = Mock(return_value=(score, ["underfilled"]))
        self.model.observe = Mock(return_value=(np.array([5, 10]), self.region, 0.1))
        self.assertEqual(shared.predict(self.image)[1], ["vacancy"])
        self.assertEqual(shared.predict(self.image, False)[1], ["underfilled"])
        shared.primary.return_value = (score, ["overfilled"])
        self.assertEqual(shared.predict(self.image)[1], ["overfilled"])
        shared.model.locate.assert_called_once()
