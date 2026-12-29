import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_redirect as redirect


class RedirectTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((50, 80, 3), "B")
        self.empty = np.zeros(self.image.shape[:2], bool)
        self.span = SimpleNamespace(
            limits=([50, 80], 7, 2), dense=(None, None, None, 10, None)
        )
        self.grid = np.zeros((2, 49, 106, 2))
        self.grid[1, 24, 5] = [32, 0]
        self.record = (np.array([3, 3, 1]), None, self.grid)
        self.records = [self.record] * 4

    def test_exclude_view_toward_neighbor(self):
        points = np.array([[0, 0], [32, 0]])
        angles = np.tile([0, 90, 180, 270], (2, 1))
        np.testing.assert_array_equal(
            redirect.directions(points, angles, 10),
            [[False, True, True, True], [True, True, False, True]],
        )

    def test_skip_extra_distant_or_incomplete_views(self):
        with patch.object(redirect, "realign") as rank:
            for n, gap, third in [(3, 32, 1), (4, 55, 1), (4, 32, 3)]:
                self.grid[1, 24, 5] = [gap, 0]
                self.record[0][2] = third
                self.assertIs(
                    redirect.review(
                        self.image, self.span, self.empty, self.records[:n]
                    ),
                    self.empty,
                )
            rank.assert_not_called()

    def test_protect_same_area_at_other_location(self):
        prior = self.empty.copy()
        prior[3, 4] = True
        with (
            patch.object(
                redirect.extent_dense,
                "outline",
                side_effect=lambda shape, *args: (
                    np.eye(*shape, dtype=bool) & (np.indices(shape)[0] == 0)
                ),
            ),
            patch.object(redirect, "realign") as rank,
        ):
            self.assertIs(
                redirect.review(self.image, self.span, prior, self.records), prior
            )
            rank.assert_not_called()

    def test_inverse_rotations_and_support(self):
        target = self.empty.copy()
        target[5:10, 15:20] = True
        for changes, expected in [(3, target), (2, self.empty)]:
            responses = []
            for turn in range(4):
                mark = target.copy()
                mark[turn, 0] = True
                responses.append((60 if turn < changes else 0, np.rot90(mark, turn)))
            with patch.object(redirect, "realign", side_effect=responses):
                result = redirect.review(
                    self.image, self.span, self.empty, self.records
                )
                np.testing.assert_array_equal(result, expected)
