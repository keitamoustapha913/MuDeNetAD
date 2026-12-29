import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_item_vacancy as vacancy


class ItemVacancyTest(unittest.TestCase):
    def test_positions_follow_long_axis(self):
        points = [(2, 1, 0.9), (1, 4, 0.7)]
        with patch.object(vacancy.interior, "centers", return_value=points):
            for shape, expected in [
                ((6, 3), [[2, 1], [1, 4]]),
                ((5, 8), [[1, 4], [2, 1]]),
            ]:
                centers = vacancy.ordered_centers(
                    [np.zeros(shape, "B")], np.ones(shape, bool), 2, 1
                )
                np.testing.assert_array_equal(centers[0], expected)

    def test_rare_center_does_not_expand_support(self):
        area = vacancy.support([[(2, 1)]] * 19 + [[(7, 1)]], 1, (3, 10))
        self.assertTrue(area[1, 2])
        self.assertFalse(area[1, 7])

    def test_learn_positions_from_foreground(self):
        area = np.ones((3, 9), bool)
        fg = area.copy()
        fg[:, 2::3] = False
        loc, labels = vacancy.samples(area, [np.array([[0, 1], [3, 1], [6, 1]])], [fg])
        self.assertEqual(len(labels), fg.sum())
        state = torch.get_rng_state()
        prob = vacancy.fit(loc, labels, 42, 3, steps=80)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(prob[labels[:, 0]].argmax(1), labels[:, 1])

    def test_only_partial_vacancies_in_whole_region_alarms(self):
        area = np.ones((2, 6), bool)
        prob = np.eye(3)[np.tile(np.arange(3).repeat(2), 2)]
        test = np.stack([area] * 5)
        test[1:3, :, 2:4] = False
        test[3] = False
        test[4, :, :4] = False
        eligible = np.array([True, True, False, True, True])
        batches = [area[None], area[None], test]
        changes = vacancy.propose(prob, area, batches, eligible)
        self.assertEqual(set(changes), {1, 4})
        for i in changes:
            np.testing.assert_array_equal(changes[i], ~test[i])
        self.assertEqual(vacancy.propose(prob * 0, area, batches, eligible), {})
        self.assertEqual(
            vacancy.propose(prob, area, [area[None], test[4:5], test], eligible), {}
        )

    def test_equal_area_shifted_alarm_is_preserved(self):
        cell = np.zeros((8, 8), bool)
        cell[:4] = True
        other = ~cell
        train = np.zeros((1, 8, 8, 3), "B")
        with (
            patch.object(vacancy.inventory, "peaks", return_value=np.zeros((4, 3))),
            patch.object(vacancy.inventory, "scale", return_value=(2, 3)),
            patch.object(vacancy, "ordered_centers") as centers,
        ):
            self.assertEqual(
                vacancy.review([train] * 3, None, [cell], [cell], [other], 42), {}
            )
            centers.assert_not_called()
