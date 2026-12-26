import unittest

from normal_parts.anchor_progress import replay
from normal_parts.anchor_review import accept


class AnchorTests(unittest.TestCase):
    def test_require_large_body_and_preserve_overlapping_warnings(self):
        self.assertTrue(accept(60, 50, 5, 8, 0))
        self.assertFalse(accept(50, 50, 5, 8, 0))
        self.assertFalse(accept(60, 50, 8, 8, 0))
        self.assertFalse(accept(60, 50, 5, 8, 1))

    def test_cache_must_match_prior_and_support(self):
        old = {"a": [10, 0, 4]}
        record = {
            "images": {"a": [60, 1, 10, {"hull": [7, 8]}]},
            "limit": 50,
            "low": 30,
            "overlaps": {"42": {"a": 0}},
        }
        modes = replay(old, old, record, "42")
        self.assertEqual(modes["guarded"]["a"], [10, 7, 8])
        self.assertEqual(modes["silent"], old)
        with self.assertRaises(ValueError):
            replay(old, {"a": [10, 3, 4]}, record, "42")
        record["overlaps"]["42"]["a"] = 3
        with self.assertRaises(ValueError):
            replay(old, old, record, "42")
