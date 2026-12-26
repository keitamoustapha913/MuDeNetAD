import unittest

import numpy as np

from normal_parts.paired_novelty import deviations, project
from normal_parts.paired_novelty_results import compare


class TestPairedNovelty(unittest.TestCase):
    def test_exposure_and_local_change(self):
        normal = np.full((7, 24, 24, 3), 80, np.uint8)
        query = normal[0] + 30
        self.assertFalse(deviations(normal, query).any())
        query[4:8, 5:9] = 0
        self.assertGreater(deviations(normal, query)[5, 6], 100)

    def test_projection_clipped_to_image(self):
        mask = project(np.ones((24, 24), bool), (1, 3), 4, (12, 10))
        self.assertEqual(mask.sum(), 35)
        self.assertFalse(mask[7:].any())

    def test_narrow_only_when_existing_alarm(self):
        row = {"limits": {"0": 1.0}, "images": {"a": [5, {"any_0.5": [2, 3]}]}}
        self.assertEqual(
            compare({"a": [5, 2, 7]}, row)["narrow_any_0.5"]["a"], [5, 2, 3]
        )
        self.assertEqual(
            compare({"a": [5, 0, 0]}, row)["narrow_any_0.5"]["a"], [5, 0, 0]
        )
        row["images"]["a"][1]["conflict_0.5"] = [3, 3]
        with self.assertRaises(ValueError):
            compare({"a": [5, 2, 7]}, row)
