import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.landmark_support import LandmarkSupport
from normal_parts.zone_count import (
    BINS,
    ZoneCount,
    ZoneEnsemble,
    alternatives,
    examples,
    histogram,
)
from normal_parts.zone_count_check import stats


class ZoneCountTests(unittest.TestCase):
    def setUp(self):
        zones = np.zeros((40, 100), "int32")
        for i in range(3):
            zones[5:35, 5 + 30 * i : 35 + 30 * i] = i + 1
        table = np.zeros(32**3, "f")
        table[16 * 32**2 :] = 1.0
        self.support = LandmarkSupport(zones, table, 0.8, np.full(3, 100))
        self.im = np.zeros((*zones.shape, 3), "uint8")
        for x in (10, 40, 70):
            self.im[10:20, x : x + 10] = 255

    def test_histogram_excludes_background_outside_zones(self):
        self.im[:4] = 255
        data = histogram(self.support, self.im)
        np.testing.assert_array_equal(data.sum(1), [900] * 3)
        np.testing.assert_array_equal(data[:, -1], [100] * 3)
        self.assertEqual(data.shape, (3, BINS))

    def test_synthetic_changes_conserve_zone_area(self):
        x, p = torch.tensor(examples(self.support, [self.im], 7)).float().unbind(1)
        options = alternatives(x, p, p.roll(1, 1))
        self.assertTrue((options.sum(-1) == 900).all())
        np.testing.assert_array_equal(options[0, 0, :, -1], [0, 100, 200])
        torch.testing.assert_close(options[:, :, 1], x)

    def test_learns_whole_tray_changes_and_mixed_changes(self):
        data = examples(self.support, [self.im] * 4, 42)
        before = torch.get_rng_state()
        net = ZoneEnsemble([ZoneCount.fit(data, 42, steps=150)])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        x, p = torch.tensor(data).float().unbind(1)
        variants = alternatives(x, p, p)[0]
        batch = torch.stack(
            [
                variants[:, 0],
                variants[:, 1],
                variants[:, 2],
                variants[range(3), range(3)],
            ]
        )
        expected = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [0, 1, 2]])
        np.testing.assert_array_equal(net.classify(batch), expected)
        np.testing.assert_array_equal(
            net.classify(batch[:, [2, 0, 1]]), expected[:, [2, 0, 1]]
        )

    def test_missing_marks_zone_and_extra_marks_visible_pixels(self):
        model = ZoneEnsemble([])
        model.classify = Mock(return_value=np.array([[0, 1, 2]]))
        mask, missing, extra = model.predict(self.support, self.im)
        self.assertEqual((missing, extra), (1, 1))
        self.assertTrue(mask[self.support.zones == 1].all())
        self.assertFalse(mask[self.support.zones == 2].any())
        self.assertEqual(mask[self.support.zones == 3].sum(), 100)

    def test_clean_errors_enter_pooled_dice_only(self):
        result = stats([[4, 4, 4], [0, 2, 0], [0, 0, 2]])
        self.assertEqual(result["mean"], 0.5)
        self.assertEqual(result["false_alarms"], 1)
        self.assertEqual(result["missed"], 1)
        self.assertAlmostEqual(result["dice"], 2 / 3)
