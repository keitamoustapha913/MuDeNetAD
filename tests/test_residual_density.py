import unittest

import numpy as np

from normal_parts.residual_density import groups
from normal_parts.residual_density_results import replay


class ResidualTests(unittest.TestCase):
    def test_skip_expected_objects_and_rank_by_excess(self):
        field = np.zeros((20, 30), "f")
        field[0, 0] = 100
        field[4:7, 5:7] = 4
        field[15, 20] = 9
        free = field < 100
        mass, mask = groups(field, free, 2)
        self.assertEqual(mass, 12)
        self.assertEqual(mask.sum(), 6)
        self.assertFalse(mask[0, 0])
        self.assertEqual(groups(field, free, 10)[0], 0)

    def test_intersection_accounting(self):
        old = {"x": [30, 12, 16]}
        data = {
            "limits": {q: [1, 2] for q in ("0.95", "0.99", "0.995")},
            "changes": {
                "x": {
                    "0.99": [4, [[30, 16, 22], [30, 9, 10]], [[30, 12, 14], [30, 8, 8]]]
                }
            },
        }
        outputs = replay(old, data)
        self.assertEqual(outputs["0.99_hull_touch"]["x"], [30, 19, 28])
        self.assertEqual(outputs["0.99_free_half"]["x"], [30, 16, 22])
        self.assertEqual(outputs["0.99_hull_silent"], old)
        data["changes"]["x"]["0.99"][0] = 2
        with self.assertRaises(ValueError):
            replay(old, data)
