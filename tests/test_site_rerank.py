import unittest

import numpy as np

from normal_parts.site_agreement import Agreement
from normal_parts.site_rerank import blend, combined, rank


class RerankTests(unittest.TestCase):
    def test_equal_weight_independent_units(self):
        raw = np.arange(6).reshape(2, 3).astype("f")
        np.testing.assert_allclose(blend(raw, -raw * 200), 3.5)
        np.testing.assert_array_equal(rank(np.array([1, 1, 2])), [1.5, 1.5, 3])

    def test_conditional_distance_units(self):
        d = np.random.default_rng(42).random((8, 8, 48), dtype="f")
        ids = Agreement.context(d)
        result = combined(d, ids, [])
        for index, group in enumerate(ids, 1):
            expected = np.sort(np.take_along_axis(d, group, -1), -1)[..., :4].mean(-1)
            np.testing.assert_allclose(result[index], expected, atol=1e-6)

    def test_exact_local_match_can_still_conflict(self):
        d = np.ones((1, 1, 20), "f")
        d[..., :4] = 0
        ids = np.arange(4, 20).reshape(1, 1, -1)
        np.testing.assert_array_equal(combined(d, [ids, ids], [])[:, 0, 0], [0, 1, 1])
