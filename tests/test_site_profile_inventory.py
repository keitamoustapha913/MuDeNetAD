import unittest

import numpy as np

from normal_parts import site_profile_inventory as inventory


class ProfileInventoryTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((49, 106))
        self.grids = np.stack(
            [np.stack((x + 10, y + offset), -1) for offset in (0, 40, 0)]
        )
        self.ends = np.array([45, 75, 45])
        self.scores = np.array([1.0, 0.9, 0.8])
        self.record = self.scores, self.ends, self.grids
        self.patterns = [
            np.uint8((x >= 5) & (x <= end) & (abs(y - 24) < 4)) for end in (45, 75)
        ]
        self.mask = np.ones((140, 110), bool)
        self.extra = np.zeros_like(self.mask)
        self.extra[100:117, 10:51] = True

    def decide(self, weight=0, extra=None):
        return inventory.review(
            self.record,
            np.array([45, 75]),
            np.array([40.0, 70.0]),
            self.patterns,
            8,
            100,
            0.7,
            self.mask,
            (weight, extra),
        )

    def test_reverse_detection_and_direct_repeat(self):
        self.assertFalse(self.decide().any())
        self.grids[2, :, :, 0] = 70 - self.grids[0, :, :, 0]
        self.assertFalse(self.decide().any())
        # Sharing a single end does not imply the same object.
        self.grids[2, 24, 45, 1] += 20
        self.assertIsNone(self.decide())

    def test_require_confident_third_and_distinct_pair(self):
        self.scores[2] = 0.7
        self.assertIsNone(self.decide())
        self.scores[2] = 0.8
        self.ends[1] = 45
        self.assertIsNone(self.decide())
        self.grids[1] = self.grids[0]
        self.assertIsNone(self.decide(101, self.extra))

    def test_independent_extra_takes_precedence_over_repeat(self):
        out = self.decide(101, self.extra)
        self.assertTrue(out[self.extra].all())
        self.assertTrue(out[24, 30])
        self.assertFalse(out[64, 30])
        self.assertFalse(self.extra[24, 30])

    def test_only_repeated_type_is_outlined(self):
        self.ends[1] = 45
        self.extra[100:117, 10:81] = True
        out = self.decide(101, self.extra)
        self.assertTrue(out[24, 30] and out[64, 30])
        self.assertFalse(out[self.extra].any())

    def test_ambiguous_evidence_preserves_previous_decision(self):
        self.assertIsNone(self.decide(101, None))
        self.assertIsNone(self.decide(101, np.zeros_like(self.mask)))
        self.extra[100:117, 10:66] = True
        self.assertIsNone(self.decide(101, self.extra))
        self.ends[0] = 60
        self.assertIsNone(self.decide())
