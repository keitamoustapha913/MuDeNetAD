import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.magnified_parts import populations
from normal_parts.magnified_parts_results import compare


class TestMagnifiedParts(unittest.TestCase):
    def test_population_medians(self):
        compact = SimpleNamespace(
            models={"normal": (None, np.array([[1, -1], [2, -3]]))},
            tiles=np.array([[[40]], [[10]], [[60]], [[20]]]),
        )
        self.assertEqual([x.item() for x in populations(compact)], [50, 15])
        compact.tiles = compact.tiles[:3]
        with self.assertRaises(ValueError):
            populations(compact)

    def test_guarded_overrides_and_fallback(self):
        prior = {"x": [5, 4, 4], "y": [0, 0, 0]}
        record = {
            "limits": {"training": 1, "validation": 0, "area": 20},
            "images": {
                "x": [5, {"guarded": [1, 2], "selected": [2, 3], "extended": [3, 4]}],
                "y": [0, {"area": [0, 3]}],
            },
        }
        results = compare(prior, record)
        self.assertEqual(results["guarded"]["x"], [5, 1, 2])
        self.assertEqual(results["fallback_guarded"]["x"], prior["x"])
        self.assertEqual(results["fallback_area"]["y"], [0, 0, 3])
        record["images"]["x"][1]["selected"] = [0, 3]
        with self.assertRaises(ValueError):
            compare(prior, record)

    def test_skip_ineligible_routes(self):
        prior = {"x": [5, 1, 2]}
        self.assertTrue(all(v == prior for v in compare(prior, None).values()))

    def test_strict_confirmation(self):
        from normal_parts.magnified_pair import confirmed
        from normal_parts.magnified_parts_results import verify_pair

        mask = np.array([True, True, False])
        self.assertFalse(confirmed(mask, np.array([False, True, False])))
        self.assertTrue(confirmed(mask, mask))
        old = {"guarded": [2, 3], "extended": [3, 4]}
        masks = {
            **old,
            "paired": [2, 3],
            "projected": [3, 4],
            "intersection": [2, 3],
            "union": [2, 4],
        }
        verify_pair(masks, old)
        masks["intersection"] = [1, 2]
        with self.assertRaises(ValueError):
            verify_pair(masks, old)
