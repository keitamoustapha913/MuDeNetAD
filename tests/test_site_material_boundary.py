import unittest

import numpy as np

from normal_parts import site_material_boundary as boundary


class MaterialBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.cell = np.ones((32, 24), bool)
        self.children = np.array([0, 1])
        self.regions = self.probs([16])[0].transpose(2, 0, 1).astype(bool)
        self.normal = self.probs([13, 15, 18])
        self.test = self.probs([10, 14, 18, 22, 31])

    def probs(self, limits):
        y = np.indices(self.cell.shape)[0]
        before = y[None] < np.array(limits)[:, None, None]
        return np.stack([before, ~before], -1).astype("f")

    def test_only_excess_beyond_healthy_range_is_marked(self):
        out = boundary.proposals(
            self.normal, self.test, self.cell, self.regions, self.children
        )
        self.assertEqual(list(out), [0, 3])
        self.assertEqual(np.where(out[0].any(1))[0].tolist(), [10, 11, 12])
        self.assertEqual(np.where(out[3].any(1))[0].tolist(), [18, 19, 20, 21])

    def test_swapping_axes_and_label_order_preserves_result(self):
        original = boundary.proposals(
            self.normal, self.test, self.cell, self.regions, self.children
        )
        swapped = boundary.proposals(
            self.normal.swapaxes(1, 2),
            self.test.swapaxes(1, 2),
            self.cell.T,
            self.regions.swapaxes(1, 2),
            self.children[::-1],
        )
        self.assertEqual(original.keys(), swapped.keys())
        for i in original:
            np.testing.assert_array_equal(original[i], swapped[i].T)

    def test_uncertain_normal_region_declines(self):
        self.assertEqual(
            boundary.proposals(
                self.normal * 0.4, self.test, self.cell, self.regions, self.children
            ),
            {},
        )

    def test_retains_entire_compartment_and_unrelated_alarms(self):
        alerts = np.zeros((len(self.test), 3), bool)
        alerts[0, 0] = alerts[3, 2] = True
        changes = {0: self.cell}
        boundary.refine(
            changes,
            self.normal,
            self.test,
            self.cell,
            self.regions,
            self.children,
            alerts,
        )
        self.assertEqual(list(changes), [0])
        self.assertIs(changes[0], self.cell)

    def test_empty_alarm_can_be_recovered_and_partial_alarm_trimmed(self):
        alerts = np.zeros((len(self.test), 2), bool)
        alerts[3, 1] = True
        changes = {3: self.probs([24])[0, ..., 0].astype(bool) & self.regions[1]}
        boundary.refine(
            changes,
            self.normal,
            self.test,
            self.cell,
            self.regions,
            self.children,
            alerts,
        )
        self.assertEqual(changes[0].sum(), 3 * 24)
        self.assertEqual(changes[3].sum(), 4 * 24)
