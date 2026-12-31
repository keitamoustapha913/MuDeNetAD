import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import path_material as pm
from normal_parts.path_material_results import combine


class PathTests(unittest.TestCase):
    def test_learn_colors_and_ignore_speckle(self):
        image = np.zeros((20, 30, 3), "B")
        image[6:12, :, 1] = 200
        truth = image[:, :, 1] > 0
        state = torch.get_rng_state()
        table = pm.palette([(image, truth)], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        image[0, 0, 1] = 200
        np.testing.assert_array_equal(pm.segment(table, image), truth)

    def test_abstain_without_two_supports(self):
        im = np.zeros((32, 48, 3), "B")
        self.assertIsNone(pm.crop(im, 10))
        with patch.object(pm, "discover", return_value=None):
            self.assertIsNone(pm.MaterialPath.learn([im], [], 42))

    def test_axis_and_priority(self):
        model = pm.MaterialPath()
        model.axis = 1
        mask = np.eye(10, 12, dtype=bool)
        np.testing.assert_array_equal(model.orient(mask), mask.T)
        self.assertIs(model.predict(None, mask), mask)
        empty = np.zeros_like(mask)
        with patch.object(model, "propose", return_value=None):
            self.assertIs(model.predict(None, empty), empty)

    def test_merge_and_audit(self):
        items = {"a": (7, [[0, 0], [0, 0], [1, 2]])}
        entry = [8, 1, 10, {"a": [7, 6, 9]}]
        record = {"42": entry, "7": entry}
        self.assertEqual(combine(items, record, 42)["a"][1], [[0, 0], [6, 9]])
        self.assertEqual(combine(items, record, 7)["a"][1], [[1, 2], [1, 2]])
        for row in ([7, 8, 9], [7, 2, 1], [8, 1, 1], [7, 0, 0]):
            entry[3]["a"] = row
            with self.assertRaises(ValueError):
                combine(items, record, 7)

    def test_ineligible_excursion_cannot_raise_alarm_limit(self):
        class Shift:
            def score(self, bank):
                return [np.array([2.0, 3.0])]

        bank = torch.zeros(2, 2, 3)
        self.assertEqual(pm.valid_mass(Shift(), bank), 5)
        bank[0, 1, 1] = 2
        self.assertEqual(pm.valid_mass(Shift(), bank), 0)

    def test_wide_regions_need_contact(self):
        view = np.zeros((4, 7), bool)
        view[0, 1] = True
        mask = np.ones_like(view)
        pm.extend(view, mask, np.array([False, True, True, True, False, True, True]))
        self.assertEqual(view.sum(0).tolist(), [0, 1, 4, 4, 0, 0, 0])

    def test_overlap_with_offset_and_remote_peak(self):
        view = np.zeros((5, 20), bool)
        mask = view.copy()
        mask[:4, 1:5] = True
        mask[:, 3] = True
        mask[:, 15:] = True
        pm.include_overlap(view, mask, 6, 4)
        self.assertFalse(view.any())
        view[0, 6] = True
        pm.include_overlap(view, mask, 6, 4)
        self.assertEqual(view.sum(), 18)
        self.assertFalse(view[:, 15:].any())
