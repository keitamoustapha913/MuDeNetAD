import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_occlusion as check


class OcclusionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((60, 90, 3), "B")
        self.empty = np.zeros(self.image.shape[:2], bool)
        self.points = np.array([[24, 28], [64, 34]])
        self.span = SimpleNamespace(
            limits=(np.array([57, 85]), 7, 2), dense=(None, None, None, 19, None)
        )
        self.model = SimpleNamespace(
            span=self.span,
            compact=SimpleNamespace(population=SimpleNamespace(radius=9, count=2)),
        )
        self.records = [(np.array([3, 3, 1]), None, None)] * 4

    def test_points_follow_rectangular_rotation(self):
        points = self.points
        for turn in range(4):
            self.assertEqual(
                points.tolist()[0], [[24, 28], [28, 65], [65, 31], [31, 24]][turn]
            )
            points = check.rotate(points, np.rot90(self.image, turn).shape[1])
        np.testing.assert_array_equal(points, self.points)

    def test_hide_only_in_measurement_copy(self):
        views = np.zeros((2, 49, 106), "B")
        views[0, 24, 57] = 200
        axes = np.zeros((*views.shape, 2))
        axes[0, 24, 57] = self.points[0]
        with (
            patch.object(
                check.extent_dense,
                "measure",
                side_effect=[np.array([58, 85]), np.array([42, 85])],
            ) as measure,
            patch.object(
                check.extent_dense, "outline", return_value=self.empty
            ) as outline,
        ):
            index, _ = check.locate(
                self.span,
                (views, axes, 0),
                self.points,
                18,
                self.empty.shape,
                refine=False,
            )
            self.assertEqual(index, 0)
            self.assertEqual(views[0, 24, 57], 200)
            self.assertEqual(measure.call_args.args[1][0, 24, 57], 0)
            np.testing.assert_array_equal(outline.call_args.args[1][1], [42, 85])

    def test_independent_compact_identity_and_prior_protection(self):
        target = self.empty.copy()
        target[24:30, 20:27] = True

        def result(indices, prior):
            votes = [(idx, np.rot90(target, r)) for r, idx in enumerate(indices)]
            with (
                patch.object(check, "centers", return_value=self.points),
                patch.object(check, "aligned_pair", return_value=True),
                patch.object(check, "locate", side_effect=votes),
            ):
                return check.review(self.image, self.model, prior, self.records)

        np.testing.assert_array_equal(result([0, 0, 1, 0], self.empty), target)
        self.assertIs(result([0, 0, 1, 1], self.empty), self.empty)
        existing = target.copy()
        existing[28, 25] = False
        self.assertIs(result([0] * 4, existing), existing)
        remote = np.roll(target, 37, axis=1)
        np.testing.assert_array_equal(result([0] * 4, remote), target)

    def test_large_or_unrelated_warning_is_unchanged(self):
        prior = self.empty.copy()
        prior[:3, :3] = True
        with (
            patch.object(check, "centers", return_value=self.points),
            patch.object(check, "aligned_pair") as align,
        ):
            for mask in [prior, ~self.empty]:
                self.assertIs(
                    check.review(self.image, self.model, mask, self.records), mask
                )
            align.assert_not_called()
