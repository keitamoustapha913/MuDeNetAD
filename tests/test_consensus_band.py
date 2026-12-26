import unittest

import numpy as np

from normal_parts.consensus_band import Completion, extend


class TestCompletion(unittest.TestCase):
    def test_strongest_completion_preserves_original_warning(self):
        prior = np.arange(12) < 5
        a = np.arange(12) < 10
        b = (np.arange(12) >= 1) & (np.arange(12) < 7)
        for bands in ([a, b], [b, a]):
            np.testing.assert_array_equal(extend(prior, bands), prior | b)

    def test_small_contact_or_large_growth_is_rejected(self):
        prior = np.arange(12) < 4
        for band in [np.arange(12) >= 2, np.ones(12, bool), np.arange(12) >= 4]:
            np.testing.assert_array_equal(extend(prior, [band]), prior)

    def test_empty_consensus_cannot_create_new_warning(self):
        prior = np.zeros((4, 4), bool)
        self.assertIs(Completion(None, 0).predict(None, prior), prior)
