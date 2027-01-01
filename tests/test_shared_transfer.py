import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_transfer import TransferReview, choose, projection
from normal_parts.shared_transfer_report import metrics, read, report, selected


class TestTransfer(unittest.TestCase):
    def test_change_in_both_directions(self):
        centers = np.array([[0.0, 2.0], [10.0, 2.0]])
        x = np.array([[2.0, 5.0], [6.0, 1.0]])
        np.testing.assert_allclose(
            projection(x, centers, [(0, 1), (1, 0)]), [[0.2, 0.4], [0.4, 0.2]]
        )

    def test_restore_needs_near_disappearance(self):
        args = (100, [], None, [100], [90])
        self.assertEqual(choose({"ratio": 2, "rough": [0, 0, 1]}, *args)[0], "rough")
        self.assertEqual(choose({"ratio": 2, "rough": [0, 0.3, 1]}, *args)[0], "prior")

    def test_pair_and_shortage(self):
        self.assertEqual(
            choose({}, 10, [[0.5, 0.4]], 0, [100, 100], [90, 90])[0], "pair"
        )
        self.assertEqual(
            choose({}, 10, [[0.8, 0.4]], 0, [100, 100], [90, 90])[0], "origin"
        )
        self.assertEqual(choose({}, 10, [], None, [100, 100], [85, 10]), ("missing", 1))

    def test_unrelated_route(self):
        prior = Mock()
        im = np.ones((5, 5, 3))
        self.assertIs(TransferReview(prior).predict(im), prior.predict.return_value)
        prior.predict.assert_called_once_with(im)

    def test_two_seed_benchmark(self):
        for seed in (42, 7):
            data = read(seed)
            baseline, p = data[:2]
            chosen = selected(*data)
            for name in baseline:
                if name != p:
                    self.assertEqual(chosen[name], baseline[name])
            result = report(chosen)
            before = metrics(report(baseline)["products"][p])
            after = metrics(result["products"][p])
            self.assertEqual(result["passed"], 11)
            self.assertGreater(after[0], 80)
            self.assertGreater(after[6], 80)
            self.assertGreater(after[3], before[3] + 10)
            self.assertEqual(after[5], before[5])
            self.assertEqual(after[-1], before[-1])
