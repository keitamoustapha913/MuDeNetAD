import unittest

import numpy as np

from normal_parts import site_pair_displacement as pair


class PairTests(unittest.TestCase):
    def test_summary_separates_three_sectors(self):
        x = np.array([[0, 3, 1, 1, 5, 0]])
        np.testing.assert_array_equal(pair.summaries(x, 2, 4), [[3, 3, 1, 2, 5, 5]])

    def test_control_distinguishes_extra_material_from_displacement(self):
        profile = np.array(
            [
                [8, 8, 2, 2, 8, 8],
                [8, 8, 8, 8, 8, 8],
                [2, 2, 1, 2, 8, 8],
                [8, 8, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 8, 8, 8, 8],
            ]
        )
        sizes = pair.summaries(profile, 2, 4)[:, [0, 4]]
        np.testing.assert_array_equal(
            pair.direct(profile, sizes, 2, 4, 1), [0, 0, 1, 2, 3, 3]
        )

    def test_missing_side_uses_only_training_shapes(self):
        fg = np.zeros((6, 12, 20), bool)
        fg[:2, 2:6, 1:5] = True
        fg[:2, 4:8, 15:19] = True
        fg[2:] = True
        masks = pair.render(
            np.array([0, 0, 0, 1, 2, 3]), fg, np.ones((6, 2)), 7, 13, 2, 3
        )
        self.assertEqual(masks.sum((1, 2)).tolist(), [16, 16, 240])
        self.assertFalse(masks[0, :, 7:].any())
        self.assertFalse(masks[1, :, :13].any())

    def test_review_keeps_conflicts_and_never_uses_truth_to_choose(self):
        prev = np.array(
            [[50, 0, 0], [50, 99, 10], [50, 99, 10], [10, 10, 5], [50, 1, 0]]
        )
        counts = np.zeros((5, 2, 3), int)
        counts[:, :, 1] = prev[:, None, 1]
        counts[-1, 1] = [70, 1, 1]
        out = pair.combine(
            prev,
            counts,
            np.ones(5, bool),
            10,
            np.array([False, False, True, False, False]),
        )
        np.testing.assert_array_equal(out[:, 3, 0], [0, 0, 50, 10, 70])
        np.testing.assert_array_equal(out[:, 3, 1], prev[:, 1])
        np.testing.assert_array_equal(out[:, 3, 2], [0, 0, 10, 5, 1])

    def test_learning_is_independent_of_query_order(self):
        p = np.tile([0, 4, 5, 0, 1, 0, 0, 4, 5, 0], (24, 1))
        p[-1] = 0
        a = pair.train_joint(p, 4, 6, 20, 7)
        b = pair.train_joint(np.vstack([p[:20], p[20:][::-1]]), 4, 6, 20, 7)
        np.testing.assert_allclose(a[20:], b[20:][::-1])
        self.assertEqual(a[-1].argmax(), 3)
        self.assertTrue((a[:20].argmax(1) == 0).all())
