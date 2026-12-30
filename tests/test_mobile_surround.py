import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.mobile_surround import propose
from normal_parts.mobile_surround_results import extend


class MobileSurround(unittest.TestCase):
    def test_isolate_unexplained_material(self):
        image = np.zeros((200, 300), "B")
        parts = [
            (0.8, np.array([80, 70]), np.array([1.0, 0.0])),
            (0.7, np.array([110, 130]), np.array([1.0, 0.0])),
        ]
        prob = np.zeros_like(image, "f")
        prob[55:65, 55:75] = 1
        prob[110:120, 50:65] = 1
        prob[30:40, 220:230] = 1
        prob[100:120, 220:240] = 1
        with patch(
            "normal_parts.mobile_surround.accessible",
            return_value=np.ones_like(image, bool),
        ):
            area, mask = propose(image, [(112, 17, 1)], parts, prob, [50, 70], None)
        self.assertEqual(area, 400)
        self.assertTrue(mask[100:120, 220:240].all())

    def test_uncertain_inventory_abstains(self):
        image = np.zeros((200, 300), "B")
        area, mask = propose(
            image,
            [],
            [(0.49, None, None), (1, None, None)],
            np.ones_like(image),
            [50, 70],
            None,
        )
        self.assertEqual(area, 0)
        self.assertFalse(mask.any())

    def test_guard_preserves_large_warning_and_marginal_candidate(self):
        record = {
            "examples": 20,
            "lengths": [30, 50],
            "limit": 100,
            "images": {"a": [20, 2, 110], "b": [20, 0, 105], "c": [20, 18, 150]},
        }
        base = {"a": (20, [[15, 400]]), "b": (20, [[0, 0]]), "c": (20, [[1, 230]])}
        out = extend(base, record)
        self.assertEqual([out[k][1][-1] for k in base], [[15, 400], [0, 0], [18, 150]])
        record["images"]["a"][1] = 21
        with self.assertRaises(ValueError):
            extend(base, record)
