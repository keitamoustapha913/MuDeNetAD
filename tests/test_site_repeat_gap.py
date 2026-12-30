import unittest

import numpy as np

from normal_parts import site_repeat_gap as review


class RepeatGapTests(unittest.TestCase):
    def setUp(self):
        self.pair = np.array(
            [[[110.0, 40.0], [10.0, 40.0]], [[170.0, 95.0], [10.0, 95.0]]]
        )
        self.normal = np.tile([105.0, 120.0, 145.0, 110.0], (2, 19, 15))
        self.model = review.Repeat(4, 14, 9, 65)

    def test_pitch_is_inferred_and_flat_regions_abstain(self):
        clean = [self.normal] * 12
        model = review.Repeat.learn(clean, clean)
        self.assertEqual(model.lag, 4)
        self.assertEqual(
            model.predict((150, 210), self.pair, self.normal, [100, 160], 23),
            (None, None),
        )
        flat = [self.normal * 0] * 12
        self.assertIsNone(review.Repeat.learn(flat, flat))
        self.assertIsNone(review.Repeat.learn([], clean))

    def test_sustained_disruption_follows_the_free_end(self):
        views = self.normal.copy()
        views[0] = np.random.default_rng(42).uniform(50, 200, views[0].shape)
        a, b = self.model.predict((150, 210), self.pair, views, [100, 160], 23)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(a[40, 100])
        self.assertFalse(a[40, 20])
        self.assertFalse(a[95, 150])

    def test_dark_gap_requires_two_distinct_anchors(self):
        views = self.normal.copy()
        views[1, :, 10:30] = 0
        a, b = self.model.predict((150, 210), self.pair, views, [100, 160], 23)
        self.assertIsNone(a)
        self.assertTrue(b[40, 140] and b[95, 140])
        self.pair[1, 1] = self.pair[0, 1]
        self.assertEqual(
            self.model.predict((150, 210), self.pair, views, [100, 160], 23),
            (None, None),
        )
