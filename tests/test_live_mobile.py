import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import live_mobile as live


class MobileReviewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((64, 96, 3), np.uint8)
        self.region = np.zeros(self.image.shape[:2], bool)
        self.region[5:-5, 5:-5] = True
        self.empty = np.zeros_like(self.region)
        self.evaluate = Mock()
        self.model = live.MobileReview(
            lambda im: im[..., 0],
            (None, None, {"threshold": 1}),
            4,
            ((1, 2, 3), self.evaluate),
            None,
            lambda x: x,
            12,
            6,
            np.array([10, 8]),
        )
        for name, value in (
            ("geometry", True),
            ("enclosure", self.region),
            ("texture", self.empty),
            ("evidence", [12, 9]),
        ):
            patcher = patch.object(live.spectrum, name, return_value=value)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)
        self.points = np.ones((1, 4, 3)) * 2
        patcher = patch.object(live.mobile, "scan", return_value=self.points)
        self.scan = patcher.start()
        self.addCleanup(patcher.stop)

    def test_require_both_shortage_signals(self):
        self.evidence.return_value = [9, 3]
        self.assertIs(self.model.predict(self.image, self.empty), self.region)
        self.scan.assert_not_called()
        self.evidence.return_value = [9, 4]
        self.points[:] = 0
        self.assertIs(self.model.predict(self.image, self.empty), self.empty)

    def test_keep_local_marks(self):
        small = self.empty.copy()
        small[6:9, 7:9] = True
        self.assertIs(self.model.predict(self.image, small), small)
        self.scan.assert_not_called()

    def test_identity_conflict_requires_plausible_individuals(self):
        for distance, expected in ((3, self.region), (4, self.empty)):
            self.evaluate.return_value = iter([((0, 3, distance), None, None, 0)])
            self.assertIs(self.model.predict(self.image, self.empty), expected)

    def test_fragment_replaces_full_warning(self):
        self.points[0, -1] = 0
        centers = np.full((5, 2), 20)
        diffs = np.zeros((5, 25, 25))
        diffs[4, 12, 12] = 1
        self.evaluate.return_value = iter([((2, 0, 0), centers, diffs, 0)])
        mask = self.model.predict(self.image, self.region)
        self.assertEqual(mask.sum(), 1)
        self.assertTrue(mask[20, 20])
