import unittest

import numpy as np

from normal_parts import site_joint_profiles as joint


class JointProfilesTests(unittest.TestCase):
    def setUp(self):
        self.shape = (200, 190)
        self.expected = np.array([58, 86])
        self.ends = np.array([58, 86, 86])
        y, x = np.mgrid[:49, :106]
        self.grid = np.stack(
            [np.stack([x + 20, y + offset], axis=-1) for offset in [10, 70, 130]]
        ).astype("f")
        self.patterns = np.zeros((2, 49, 106), "B")
        self.patterns[0, 19:30, 5:58] = 1
        self.patterns[1, 19:30, 5:86] = 1

    def scans(self):
        records = []
        for i, code in enumerate(joint.FLIPS):
            order = np.roll(np.arange(3), i)
            grid = joint.restore(self.grid[order], self.shape, code)
            if code in (0, 1):
                grid = grid[:, ::-1]
            records.append((None, self.ends[order], grid))
        return records

    def predict(self, records):
        return joint.propose(
            [(None, records)],
            0,
            self.shape,
            self.expected,
            (None, None, None, 10, self.patterns),
        )

    def test_reflections_restore_order_and_both_strip_edges(self):
        grids, ends = joint.match(self.scans(), self.shape)
        for grid, lengths in zip(grids, ends, strict=True):
            np.testing.assert_array_equal(grid, self.grid)
            np.testing.assert_array_equal(lengths, self.ends)

    def test_identifies_both_long_copies_despite_one_wrong_measurement(self):
        records = self.scans()
        records[0][1][2] = 14
        members = self.predict(records)
        mask = joint.reconcile(np.zeros(self.shape, bool), members)
        self.assertIs(joint.reconcile(mask, members), mask)
        np.testing.assert_array_equal(joint.reconcile(members[0], members), mask)
        self.assertTrue(mask[94, 70] and mask[154, 70])
        self.assertFalse(mask[34, 70])
        records[1][1][0] = 14
        self.assertIsNone(self.predict(records))

    def test_reversed_duplicate_is_one_object(self):
        self.grid[2] = self.grid[1]
        self.grid[2, :, :, 0] = 131 - self.grid[1, :, :, 0]
        self.assertIsNone(self.predict(self.scans()))

    def test_single_type_cannot_explain_which_is_repeated(self):
        self.ends[:] = 58
        self.assertIsNone(self.predict(self.scans()))
