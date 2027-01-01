import unittest

import numpy as np

from context_disagreement import alternatives
from context_disagreement_audit import verify


class DisagreementTest(unittest.TestCase):
    def test_conflict_requires_a_larger_disjoint_region(self):
        prior = np.array([True, False, False])
        proposal = ~prior
        result = alternatives(prior, proposal)
        self.assertIs(result["disjoint"], proposal)
        self.assertTrue(result["union"].all())
        for other in (np.ones_like(prior), np.roll(prior, 1)):
            self.assertIs(alternatives(prior, other)["disjoint"], prior)
        empty = np.zeros_like(prior)
        self.assertIs(alternatives(empty, proposal)["union"], empty)

    def test_union_must_preserve_both_areas(self):
        result = {"larger": [7, 3, 4], "disjoint": [7, 3, 4], "union": [7, 4, 6]}
        verify([7, 1, 2], result)
        with self.assertRaises(ValueError):
            verify([7, 0, 2], result)
