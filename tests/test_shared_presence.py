import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_presence import Mixture, select


class TestPresence(unittest.TestCase):
    def test_only_if_empty(self):
        signals = {"present": [[0, 0, 0.4], [0, 0, 0.5]]}
        for core, expected in [
            ([1.0, 1.0], [True, False]),
            ([1.0, 1.1], [False, True]),
        ]:
            np.testing.assert_array_equal(
                select(core, signals, "present", 2, 0.5), expected
            )

    def test_no_missing_pattern(self):
        model = Mixture()
        model.evidence = Mock(return_value=([0.5], {"present": [[1.0, 2.0, 3.0, 3.0]]}))
        model.masks = Mock(return_value=[np.ones((2, 2), bool)])
        im = np.zeros((2, 2, 3))
        prior = np.eye(2, dtype=bool)
        self.assertIs(model.predict(im, prior), prior)
        self.assertFalse(model.predict(im).any())

    def test_decisions(self):
        from normal_parts.shared_presence_report import dataset, replay, report, summary

        for seed, alarms, hits in [(42, 12, 393), (7, 21, 390)]:
            data = dataset(seed)
            self.assertEqual(
                [p for p, v in data[1].items() if v is not None], ["breakfast_box"]
            )
            result = report(replay(*data, "present"))
            self.assertEqual(summary(result["products"]["breakfast_box"])[4:], [75, 1])
            self.assertEqual(summary(result["all"])[4:], [hits, alarms])
            with self.assertRaises(ValueError):
                replay(*data, "present", factor=0.3)
