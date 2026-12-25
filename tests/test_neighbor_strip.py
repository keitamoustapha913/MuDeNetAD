import unittest

import numpy as np

from normal_parts.neighbor_strip import (
    calibrate,
    discover,
    fit,
    grid,
    neighbors,
    project,
    sample,
    scores,
    support,
)
from normal_parts.neighbor_strip_results import MODES, replay


class StripTest(unittest.TestCase):
    def test_graph_rotates_and_omits_diagonals(self):
        centers = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        self.assertEqual(neighbors(centers), [(1, 0), (2, 0), (3, 1), (3, 2)])
        self.assertEqual(
            neighbors(centers), neighbors(centers @ [[0, -1], [1, 0]] + 40)
        )

    def test_discover_and_remove_off_center_dark_strip(self):
        template = np.full((150, 210), 220, np.uint8)
        template[:, 108:114] = 20
        strips = discover(template, np.array([[50, 75], [150, 75]]))
        x = np.tile(sample(template, grid(*strips[0])), (20, 1, 1))
        self.assertAlmostEqual(strips[0][0][0], 110, delta=4)
        mask = project(template.shape, strips, support(x), np.array([6, 0]), [True])
        self.assertTrue(mask[75, 116])
        self.assertFalse(mask[75, 90])
        model = fit(x, 7)
        limit = calibrate(scores(x, model))
        self.assertGreater(limit[0], scores(np.ones_like(x), model)[0, 0, 0])

    def test_calibration_rejects_inconsistent_boundary(self):
        v = np.tile([[[1.0, 0.2, 0.1], [0.3, 0.4, 0.5]]], (10, 1, 1))
        np.testing.assert_allclose(calibrate(v), [0.6, -np.inf])

    def test_replay_never_replaces_existing_mask(self):
        prior = {"logical_anomalies/0": [12, 5, 8], "good/0": [0, 0, 0]}
        record = {
            m: {
                "low": [1],
                "high": [0],
                "images": {"logical_anomalies/0": [12, 11, 12, [0]]},
            }
            for m in MODES
        }
        _, rows = replay(record, prior, True)
        self.assertEqual(rows["learned"], prior)
        record["learned"]["high"] = [1]
        with self.assertRaises(ValueError):
            replay(record, prior, True)

    def test_confirmation_must_have_both_sources(self):
        prior = {"logical_anomalies/0": [12, 0, 0]}
        record = {m: {"low": [1], "high": [0], "images": {}} for m in MODES}
        record["confirmed"]["images"]["logical_anomalies/0"] = [12, 10, 12, [0]]
        with self.assertRaises(ValueError):
            replay(record, prior, True)

    def test_cells_extend_outer_boundaries_and_share_inner_ones(self):
        from normal_parts.neighbor_cell_check import cells

        c = np.array([[20, 20], [40, 20], [20, 40], [40, 40]])
        strips = [((c[i] + c[j]) / 2, c[i] - c[j]) for i, j in neighbors(c)]
        regions = cells((60, 60), c, strips)
        self.assertTrue(regions[0, 11, 11])
        self.assertFalse(regions[0, 9, 20])
        self.assertFalse(regions[0, 20, 31])
        self.assertTrue(regions[1, 20, 31])

    def test_no_majority_preserves_prior(self):
        from normal_parts.neighbor_cell_results import METHODS, compare

        prior = {"good/0": [0, 0, 10]}
        density = {"images": {"good/0": [0, [0], 0, {"learned": [0, 10]}]}}
        record = {"good/0": [0, [0], {m: [0, 20] for m in METHODS}]}
        strip = {"learned": {"low": [1, 1], "high": [0, 2]}}
        self.assertEqual(compare(record, prior, density, strip)["edge"], prior)
        strip["learned"]["high"] = [0, 0]
        self.assertEqual(
            compare(record, prior, density, strip)["edge"]["good/0"][2], 20
        )
