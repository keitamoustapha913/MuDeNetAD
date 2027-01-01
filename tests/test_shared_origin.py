import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_origin import Review


class TestOrigin(unittest.TestCase):
    def setUp(self):
        self.model = Review.__new__(Review)
        self.model.origin = Mock(regions=[])
        self.model.masks = []
        self.model.hues = []
        self.model.region = None
        self.image = np.zeros((32, 32, 3), np.uint8)
        self.whole = np.ones((32, 32), bool)
        self.local = np.eye(32, dtype=bool)

    def test_preserve_shortage(self):
        proposals = {"base": self.whole, "fixed": self.local}
        for score, expected in [(1.0, self.whole), (1.01, self.local)]:
            self.model.origin.base.evidence.return_value = ([score], {})
            self.assertIs(self.model.reviews(self.image, proposals)["safe"], expected)

    def test_count_check(self):
        self.model.origin.base.evidence.return_value = ([0.9], {})
        self.model.region = 0
        self.model.masks = [self.whole]
        self.model.origin.regions = [np.ones((8, 8), bool)]
        self.model.hues = [(0, np.zeros(360))]
        self.model.count = Mock(return_value=4)
        self.model.inventory = Mock()
        self.model.inventory.model.count = 5
        self.model.limits = np.array([4, 5])
        proposals = self.model.reviews(self.image, {})
        self.assertFalse(proposals["range"].any())
        self.assertTrue(proposals["typical"].all())

    def test_selected(self):
        from normal_parts.shared_origin_report import read, replay, report

        for seed in (42, 7):
            base, cases = read(seed)
            records = replay(base, cases, "hue", "first")
            stats = report(records)
            self.assertEqual(stats["passed"], 10)
            self.assertTrue(
                all(
                    m["logical_anomalies"]["passed"] for m in stats["products"].values()
                )
            )
            self.assertEqual(
                stats["products"]["breakfast_box"]["logical_anomalies"]["overlap"], 78
            )
            self.assertEqual(replay(base, cases, "mix_fixed", "trim"), base)
