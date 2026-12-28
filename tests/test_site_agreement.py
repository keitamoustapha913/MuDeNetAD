import unittest

import numpy as np

from normal_parts.site_agreement import Agreement, fit, scores
from normal_parts.site_agreement_check import overlap, run, win


class AgreementTests(unittest.TestCase):
    def test_context_excludes_cell_even_at_edge(self):
        d = np.random.default_rng(42).random((9, 10, 335), dtype="f")
        near, far = Agreement.context(d)
        y, x = np.indices(d.shape[:2])
        for i, j in [(0, 0), (4, 5), (8, 9)]:
            r = np.maximum(abs(y - i), abs(x - j))
            for ids, mask in [(near, (r > 0) & (r <= 2)), (far, r > 2)]:
                want = d[mask].sum(0, dtype="d").argsort()[:16]
                self.assertEqual(set(ids[i, j]), set(want))
            changed = d.copy()
            changed[i, j] = 10000
            for a, b in zip((near, far), Agreement.context(changed)):
                self.assertEqual(set(a[i, j]), set(b[i, j]))

    def test_swap_changes_only_reference_agreement(self):
        rng = np.random.default_rng(5)
        model = Agreement(rng.normal(size=(28, 8, 8, 6)).astype("f"))
        queries = rng.normal(size=(4, 8, 8, 6)).astype("f")
        pairs = model.pairs(queries)
        np.testing.assert_array_equal(
            pairs[:, 1, ..., :3], np.roll(pairs[:, 0, ..., :3], 1, axis=0)
        )
        self.assertTrue(
            np.any(pairs[:, 1, ..., 3:9] != np.roll(pairs[:, 0, ..., 3:9], 1, axis=0))
        )
        a, b = [scores(pairs, [fit([pairs], 7, steps=4)]) for _ in range(2)]
        np.testing.assert_array_equal(a, b)
        mixed = scores(pairs, [fit([pairs], 7, steps=4, mixed=True)])
        self.assertFalse(np.array_equal(mixed[-1], a[-1]))
        np.testing.assert_array_equal(a[:-1], mixed[:-1])
        np.testing.assert_array_equal(
            pairs[:, 1, ..., 9], np.roll(pairs[:, 0, ..., 9], 1, axis=0)
        )
        self.assertFalse(np.array_equal(pairs[:, 2, ..., 9], pairs[:, 0, ..., 9]))

    def test_feature_replay_uses_original_context(self):
        rng = np.random.default_rng(42)
        model = Agreement(rng.normal(size=(28, 16, 16, 6)).astype("f"))
        im = rng.integers(0, 256, (120, 180, 3), dtype=np.uint8)
        original, broken = model.features(im)
        np.testing.assert_array_equal(original[..., :3], broken[..., :3])
        self.assertTrue(np.any(original[..., 3:9] != broken[..., 3:9]))

    def test_ties_and_recall(self):
        np.testing.assert_array_equal(win(np.array([-1, 0, 1])), [0, 0.5, 1])
        truth = np.zeros((20, 40), bool)
        truth[:2, :4] = True
        s = np.zeros((3, 10, 10))
        s[1, 0, 0] = 1
        s[2, 0, 0] = -1
        np.testing.assert_allclose(overlap(s, truth), [0.1, 1, 0])

    def test_holdout_requires_five(self):
        with self.assertRaises(ValueError):
            run([])
