import unittest

import numpy as np
import torch

from normal_parts.site_material_cut import compatible, inspect, refine


class MaterialCutTest(unittest.TestCase):
    def run_case(self, horizontal=False):
        def samples(cuts):
            rows = np.indices((20, 12))[0]
            a = rows < np.array(cuts)[:, None, None]
            x = np.stack((a, ~a), -1).astype(float)
            return x.swapaxes(1, 2) if horizontal else x

        grid = samples([10])[0].transpose(2, 0, 1).astype(bool)
        native = grid.repeat(8, 1).repeat(8, 2)
        test = samples([6, 14, 9, 11, 0, 20, 6, 6, 2, 18])
        test[7] = 0.5
        area = native[0].sum()
        return refine(
            (samples([9, 11]), test, samples([10])),
            native,
            grid,
            [[1, 0]],
            [area] * 6 + [area - 1, area, area, area],
        )

    def test_only_excess_beyond_validation_range(self):
        for horizontal in (True, False):
            changes = self.run_case(horizontal)
            for i, start in enumerate((6, 11)):
                control, excess = changes[i]
                np.testing.assert_array_equal(control, excess)
                expected = np.zeros((160, 96), bool)
                expected[start * 8 : (start + 3) * 8] = True
                np.testing.assert_array_equal(
                    excess.T if horizontal else excess, expected
                )

    def test_preserve_normal_missing_unrelated_and_uncertain(self):
        self.assertEqual(self.run_case()[2:8], [[None, None]] * 6)
        self.assertIsNone(inspect(None, [], 42))

    def test_narrow_surviving_material(self):
        for control, learned in self.run_case()[8:]:
            self.assertIsNone(control)
            self.assertEqual(learned.sum(), 7 * 12 * 64)

    def test_identity_and_rng_isolation(self):
        x = torch.tensor([[1.0, 0.0] * 8 + [0.0, 1.0] * 8])
        query = torch.cat([x, x.roll(16, 1), x[:, :16].repeat(1, 2), x * 0.5])
        state = torch.get_rng_state()
        for seed in (42, 7):
            np.testing.assert_array_equal(
                compatible(x, query, seed), [True, False, False, False]
            )
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
