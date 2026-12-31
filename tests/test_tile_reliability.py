import unittest

import numpy as np

from tile_reliability import calibrate, leave_one_out, nearby, score


class ReliabilityTest(unittest.TestCase):
    def test_held_out_statistics_match_refitting(self):
        x = np.random.default_rng(42).random((6, 8, 9, 3))
        for i, actual in enumerate(leave_one_out(x)):
            others = np.delete(x, i, 0)
            np.testing.assert_allclose(
                actual, score(x[i], others.mean(0), others.std(0)), rtol=1e-6
            )
        with self.assertRaises(ValueError):
            list(leave_one_out(x[:2]))

    def test_neighborhood_excludes_one_copy_of_tied_maximum(self):
        fields = np.ones((5, 9, 9), dtype="f")
        fields[:2, 1, 1] = 9
        fields[2, 7, 7] = 4
        grow, valid, maximum, limit, reference = calibrate(fields[:3], fields[3:])
        self.assertEqual((grow, valid, maximum), (1, 1, 9))
        expected = max(
            (x / (grow + nearby(np.delete(fields, i, 0).max(0)))).max()
            for i, x in enumerate(fields)
        )
        self.assertEqual(limit, expected)
        np.testing.assert_array_equal(reference, nearby(fields.max(0)))
