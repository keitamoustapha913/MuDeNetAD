import unittest
from unittest.mock import Mock

import numpy as np

from joint_edit import agree, apply_edit, variants
from joint_edit_report import METHODS, compare, load, recount, starting
from normal_parts.warning_cache import score


class JointEditTests(unittest.TestCase):
    def test_vote(self):
        prior = np.array([[True, True, False, False]])
        first = np.array([[True, False, True, True]])
        second = np.array([[False, False, True, False]])
        expected = np.array([[True, False, True, False]])
        models = {42: Mock(), 7: Mock()}
        models[42].options.return_value = {"local": first, "vote": first}
        models[7].options.return_value = {"local": second}
        choices = variants(models, None, prior)
        np.testing.assert_array_equal(choices["local"], expected)
        self.assertNotIn("vote", choices)
        self.assertEqual(variants(models, None, prior & False), {})
        self.assertIs(agree(prior, prior & False, prior & False), prior)

    def test_direct_count(self):
        rng = np.random.default_rng(42)
        for _ in range(50):
            prior, truth, revised = rng.random((3, 8, 8)) > 0.5
            add = revised & ~prior
            remove = prior & ~revised
            values = [int(z.sum()) for z in (add, add & truth, remove, remove & truth)]
            result = recount(score(prior, truth), {"local_7": values})
            for suffix, mask in [
                ("", revised),
                ("_grow", prior | revised),
                ("_trim", prior & revised),
            ]:
                computed = apply_edit(
                    prior, {"local_7": revised}, "local_7", suffix[1:] or "both"
                )
                np.testing.assert_array_equal(computed, mask)
                self.assertEqual(result["local_7" + suffix], score(mask, truth))

    def test_bad_votes(self):
        for changes in [
            {"vote_42": [1, 1, 0, 0]},
            {"local": [1, 0, 0, 0]},
            {"local_7": [0, 0, 3, 2]},
            {"local_7": [1, 0, 0, 0], "vote_7": [1, 1, 0, 0]},
        ]:
            with self.assertRaises(ValueError):
                recount([4, 1, 3], changes)

    def test_archive(self):
        base = starting()
        data = load(base)
        for method in METHODS:
            for suffix in ("", "_trim", "_grow"):
                result, _ = compare(base, data, method + suffix)
                self.assertEqual(result["all"]["combined"]["healthy_alarms"], 0)
                self.assertEqual(result["all"]["combined"]["count"], 993)

    def test_asymmetric(self):
        from joint_edit import asymmetric

        prior = np.array([[True, True, False]])
        revised = np.array([[True, False, True]])
        choices = {"vote_7": revised}
        deltas = {"local_7": [1, 1, 1, 0], "vote_7": [1, 1, 1, 0]}
        for matched in (False, True):
            if matched:
                choices["match_7"] = revised
                deltas["match_7"] = deltas["vote_7"]
            output = asymmetric(prior, choices, "_7")
            np.testing.assert_array_equal(output, [[True, False, matched]])
            counts = recount(score(prior, revised), deltas)
            self.assertEqual(score(output, revised), counts["asymmetric_7"])
