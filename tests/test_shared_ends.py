import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_ends import (
    Ends,
    Inspector,
    align,
    direction,
    orientations,
    straight,
)


class TestEnds(unittest.TestCase):
    def setUp(self):
        self.pair = np.zeros((4, 2, 21, 21, 3), "B")
        self.pair[:, 1, 10, :16, 2] = 125
        self.image = np.zeros((60, 60, 3), "B")

    def test_find_consistent_end_and_reject_symmetry(self):
        self.assertEqual(direction(self.pair), 1)
        self.assertEqual(direction(self.pair[:, ::-1]), 0)
        self.pair[:, 0] = self.pair[:, 1]
        self.assertIsNone(direction(self.pair))
        self.assertIsNone(direction(self.pair * 0))

    def test_offset_straight_line_and_partial_line(self):
        x = np.roll(self.pair[:, 1], 3, axis=1)
        self.assertTrue((straight(x) == 1).all())
        x[:, :, 7:] = 0
        self.assertTrue((straight(x) < 0.5).all())

    def test_reuse_orientation_bank_without_mutating_it(self):
        body = np.zeros((25, 25), "f")
        body[10:15, 7:18] = 160
        tip = np.zeros_like(body)
        tip[12, 18:] = 1
        parts = SimpleNamespace(
            body=body, extension=tip, count=1, typical=220, threshold=50
        )
        poses = orientations(parts)
        original = poses[0].copy()
        self.assertEqual(align(self.image, parts, poses), [])
        self.image[25:35, 19:41, 2] = 160
        rows = align(self.image, parts, poses)
        self.assertEqual(len(rows), 1)
        self.assertGreater(rows[0][0], 0.85)
        np.testing.assert_array_equal(poses[0], original)
        a, b = rows[0][1]
        np.testing.assert_allclose(a[:, 0], -b[:, 0])
        self.assertEqual(rows[0][2][0].shape, (12, 12, 3))

    def test_add_to_small_warning_and_protect_large_warning(self):
        model = Ends(None, None, 0, None, None, np.ones(2))
        mat = np.array([[1, 0, 10], [0, 1, 10]], dtype="f")
        crop = self.pair[0, 1]
        prob = np.zeros((21, 21), "f")
        prob[8:13, 3:15] = 0.9
        model.rank = Mock(return_value=[(1, mat, crop, prob), (2, mat, crop, prob)])
        prior = np.zeros(self.image.shape[:2], bool)
        prior[1, 2] = True
        out = model.options(self.image, prior)
        self.assertIs(out["network"], prior)
        self.assertEqual(out["complete"].sum(), 61)
        self.assertTrue(out["complete"][1, 2])
        self.assertTrue(out["complete"][20, 15])
        self.assertEqual(prior.sum(), 1)
        model.rank.reset_mock()
        prior[:4, :] = True
        self.assertIs(model.options(self.image, prior)["complete"], prior)
        model.rank.assert_not_called()

    def test_skip_unsupported_collection(self):
        self.assertIsNone(Ends.learn(None, [], [], 42))
        mask = self.image[:, :, 0] > 0
        base = Mock()
        base.predict.return_value = mask
        self.assertIs(Inspector(base, None).predict(self.image), mask)
