import unittest

import numpy as np
import torch

from normal_parts.site_pose import Pose, align, fit, project
from normal_parts.site_pose_results import review
from normal_parts.site_set import Occupancy


class PoseTests(unittest.TestCase):
    def test_recover_similarity_from_other_positions(self):
        points = torch.tensor([[-2.0, -1.0], [2.0, -1.0], [0.0, 2.0], [20.0, 4.0]])
        shift = (
            0.08 * points
            + 0.03 * torch.stack([-points[:, 1], points[:, 0]], 1)
            + torch.tensor([2.0, -1.0])
        )
        data = shift.clone()
        data[-1] = 100
        out = project(points, data[None], torch.tensor([[[1.0], [1.0], [1.0], [0.0]]]))
        torch.testing.assert_close(out[0], shift)

    def test_collinear_sites(self):
        c = np.array([[1.0, 2.0], [3.0, 2.0]])
        pose = Pose(c, 3, None, 1, None)
        mat = pose.matrix(np.array([[4.0, 7.0], [4.0, 11.0]]))
        np.testing.assert_allclose(mat, [[0, -2, 8], [2, 0, 5]])

    def test_table_alignment(self):
        labels = np.tile(np.array([1, 1, 2, 2]), (4, 1))
        model = Occupancy(None, labels, labels < 0, np.array([2.0, 3.0]), None)
        moved = align(model, np.array([[1.0, 0, 1.0], [0, 1, 0]]))
        np.testing.assert_array_equal(moved.labels[0], [1, 1, 1, 2])
        self.assertTrue(moved.outside[:, 0].all())
        self.assertIs(align(model, np.zeros((2, 3))), model)

    def test_review_keeps_other_sources(self):
        old = {"x": [5, 1, 3]}
        for size, pred in [(2, 4), (3, 0), (3, 4)]:
            data = {"fixed": {"x": [5, 1, size]}, "new": {"x": [5, min(pred, 2), pred]}}
            self.assertEqual(
                review(old, data, "new"), data["new"] if size == 3 and pred else old
            )
        with self.assertRaises(ValueError):
            review(old, {"fixed": {}, "new": {}}, "new")

    def test_fit_is_repeatable(self):
        c = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
        rows = np.tile(np.c_[np.ones(3), c], (5, 1, 1))
        with torch.random.fork_rng(devices=[]):
            a, b = [Pose(c, 2, *fit(c, rows, 42, steps=3)) for _ in range(2)]
        np.testing.assert_array_equal(a.locations(rows), b.locations(rows))
