import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.rind import Context, features, limits, project, proposals, select
from normal_parts.rind_results import replay


class RindTests(unittest.TestCase):
    def test_context_outside_discovered_area(self):
        im = np.full((100, 100, 3), 150, "B")
        mask = np.zeros(im.shape[:2], bool)
        mask[30:71, 30:71] = True
        before = features(im, mask)
        self.assertEqual(before.shape, (11, 11, 24))
        im[:, 10:20] = 50
        after = features(im, mask)
        np.testing.assert_array_equal(before[:, :, :3], after[:, :, :3])
        self.assertLess(after[0, 0, 16], before[0, 0, 16])

    def test_component_controls_and_projection(self):
        f = np.zeros((10, 10), "f")
        f[1, 1] = 6
        f[5:8, 5:8] = 2
        mask = np.ones_like(f, bool)
        opts = proposals(f, mask)
        self.assertEqual([x.sum() for _, x in opts], [1, 9, 9])
        self.assertEqual([v for v, _ in opts], [6, 2, 18])
        full = np.zeros((60, 60), bool)
        full[10:50, 15:55] = True
        result = project(full, opts[0][1], 0)
        self.assertTrue(result[14, 19])
        mask[:] = False
        self.assertFalse(proposals(f, mask))

    @patch("normal_parts.rind.region", return_value=None)
    def test_unsupported_and_prior(self, region):
        self.assertIsNone(Context.learn([], [], (42, 7)))
        prior = np.eye(10, dtype=bool)
        self.assertIs(Context().predict(None, prior), prior)

    def test_calibration(self):
        for bad in [[], [[1, 2]], [[1, 2, np.nan]]]:
            with self.assertRaises(ValueError):
                limits(bad)
        cut = limits([[1, 2, 4], [2, 1, 1]])
        self.assertIsNone(select([3, 5, 8], cut))
        self.assertEqual(select([3.1, 0, 0], cut), 0)

    def test_replay_preserves_prior(self):
        rows = {"a": {"x": [8, 0, 0], "y": [8, 1, 2]}}
        proposal = [8, [4, 2, 5], [[[2, 2], [3, 4], [4, 6]]] * 3]
        data = {"a": {"cal": [[2, 2, 5]], "images": {"x": proposal, "y": proposal}}}
        out = replay(rows, data, {"a"})
        self.assertEqual(out["a"], {"x": [8, 3, 4], "y": [8, 1, 2]})
        proposal[-1].clear()
        with self.assertRaises(ValueError):
            replay(rows, data, {"a"})
