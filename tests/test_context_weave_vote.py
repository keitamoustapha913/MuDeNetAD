import unittest

import numpy as np

from context_weave_overlap import histogram
from context_weave_vote import combine
from context_weave_vote_report import measure
from normal_parts.warning_cache import score


class VoteTests(unittest.TestCase):
    def test_histogram_equals_direct(self):
        rng = np.random.default_rng(42)
        for _ in range(12):
            masks = rng.random((3, 20, 20)) > 0.3
            truth = rng.random((20, 20)) > 0.5
            row = histogram(masks, truth)
            for method in (
                "original",
                "replace",
                "pair",
                "guard",
                "majority",
                "trim",
                "compact",
                "contained",
                "extend",
            ):
                self.assertEqual(
                    measure(row, method), score(combine(*masks, method), truth)
                )

    def test_shared_mistake(self):
        base = np.arange(12) < 5
        a = ~base
        np.testing.assert_array_equal(combine(base, a, a, "pair"), a)
        np.testing.assert_array_equal(combine(base, a, a, "guard"), base)

    def test_half_is_insufficient(self):
        base = np.arange(8) < 4
        a = np.arange(8) < 8
        np.testing.assert_array_equal(combine(base, a, a, "extend"), base)

    def test_bad_input(self):
        a = np.ones(10, bool)
        with self.assertRaises(ValueError):
            combine(a, a, a[:4], "guard")
        with self.assertRaises(ValueError):
            measure([[0] * 8, [1] * 8], "trim")

    def test_confirmed_trim(self):
        from unittest.mock import Mock

        from context_weave_vote import SpatialReview

        base = np.arange(12) < 10
        a = np.arange(12) < 7
        b = np.arange(12) < 8
        primary, witness = Mock(), Mock()
        review = SpatialReview(primary, witness)
        primary.propose.return_value = {"full": a}
        witness.propose.return_value = {"full": b}
        np.testing.assert_array_equal(review.refine(None, base), b)
        witness.propose.return_value = {}
        self.assertIs(review.refine(None, base), base)

    def test_five_product_guard(self):
        from context_weave_vote_report import results

        rows = list(results())
        totals = {r[0]: r[2:8] for r in rows if r[1] == "all"}
        self.assertEqual(totals["pair"][-2:], (5, 412))
        self.assertEqual(totals["guard"][-2:], (0, 417))
        self.assertEqual(totals["contained"], (10, 6, 4, 10, 0, 417))
        self.assertTrue(
            all(
                r[8] > 85 and r[10] > 80 and r[11] > 80
                for r in rows
                if r[0] == "contained"
            )
        )
