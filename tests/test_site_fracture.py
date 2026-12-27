import unittest

from normal_parts.site_fracture_results import KEY, apply


class FractureTest(unittest.TestCase):
    def test_only_substantial_loss(self):
        rows = {"a": {"p": [40, 1, 1]}, "b": {"q": [40, 3, 4]}}
        opts = {KEY: [5, 20]}
        data = (
            {"a": True, "b": None},
            {"7": {"limits": {"area": 100}, "images": {"p": [40, opts]}}},
        )
        self.assertEqual(apply(rows, data, "7"), rows)
        opts[KEY] = [5, 21]
        changed = apply(rows, data, "7")
        self.assertEqual(changed["a"]["p"], [40, 5, 21])
        self.assertEqual(changed["b"], rows["b"])
        self.assertEqual(rows["a"]["p"], [40, 1, 1])
