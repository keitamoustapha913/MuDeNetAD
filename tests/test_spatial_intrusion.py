import unittest

from normal_parts.spatial_intrusion_results import compare


class SpatialTest(unittest.TestCase):
    def test_require_majority(self):
        prior = {"x": [5, 0, 0]}
        maps = {"gap": [3, 4], "patch": [3, 5], "common": [2, 3], "union": [4, 6]}
        records = {"images": {"x": [5, maps]}}
        variants = compare(prior, records)
        self.assertEqual(variants["majority"], prior)
        self.assertEqual(variants["any"]["x"], [5, 4, 6])
        maps["common"] = [3, 4]
        maps["union"] = [3, 5]
        self.assertEqual(compare(prior, records)["majority"]["x"], [5, 3, 5])
        maps["union"] = [3, 6]
        with self.assertRaises(ValueError):
            compare(prior, records)
