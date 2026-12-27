import unittest

import numpy as np

from normal_parts.finish_area import expand, regions
from normal_parts.finish_area_results import before, current, supported
from normal_parts.five_product_audit import audit


class FinishTest(unittest.TestCase):
    def test_support(self):
        self.assertFalse(supported(2, 2, 169))
        self.assertFalse(supported(3, 2, 168))
        self.assertTrue(supported(3, 2, 169))

    def test_region(self):
        field = np.zeros((50, 50), "f")
        self.assertEqual(regions(field, [0])[0], 0)
        field[10:30, 10:30] = 2
        field[41:, 41:] = 1
        _, core, area = regions(field, [1.5])
        self.assertGreater(area.sum(), core.sum())
        self.assertFalse(area[-1, -1])
        mask = expand(area, (200, 200), 2)
        self.assertTrue(mask[80, 80])
        self.assertFalse(mask[-1, -1])

    def test_replay(self):
        for seed in ("42", "7"):
            old = before(seed)
            new = current(seed)
            changes = [
                (v, d[k])
                for name, d in new.items()
                for k, v in old[name].items()
                if v != d[k]
            ]
            self.assertEqual(len(changes), 1 if seed == "42" else 0)
            if changes:
                prior, after = changes[0]
                self.assertEqual(prior[2], 0)
                self.assertGreater(after[1], 0)
            for name, group, (_, _, _, alarms, passed) in audit(new):
                self.assertTrue(passed)
                if name == "all":
                    self.assertEqual(alarms, 2)
