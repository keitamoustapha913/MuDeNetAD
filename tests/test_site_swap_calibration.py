import unittest

import cv2 as cv
import numpy as np

from normal_parts.site_swap_calibration import (
    Study,
    areas,
    ceiling,
    evaluate,
    standardize,
)


class CalibrationTests(unittest.TestCase):
    def test_cells_match_nearest_neighbor_for_uneven_sizes(self):
        rng = np.random.default_rng(42)
        truth = rng.random((37, 59)) < 0.2
        area, hit = areas(truth, side=8)
        small = rng.random((8, 8)) < 0.3
        mask = (
            cv.resize(small.astype("B"), (59, 37), interpolation=cv.INTER_NEAREST) > 0
        )
        self.assertEqual(area[small.ravel()].sum(), mask.sum())
        self.assertEqual(hit[small.ravel()].sum(), (mask & truth).sum())

    def test_tied_scores_cannot_split_healthy_and_damaged_cells(self):
        s = np.array([3, 3, 1])
        area = np.array([4, 4, 4])
        hit = np.array([4, 0, 0])
        self.assertAlmostEqual(ceiling(s, area, hit), 200 / 3)
        self.assertEqual(ceiling(hit / area, area, hit), 100)

    def test_grid_bound_matches_all_subsets(self):
        area = np.array([13, 15, 12, 8, 7])
        hit = np.array([5, 12, 7, 0, 2])
        keep = (np.arange(32)[:, None] >> np.arange(5)) & 1
        dice = 200 * (keep @ hit) / (keep @ area + hit.sum())
        self.assertAlmostEqual(ceiling(hit / area, area, hit), dice.max())

    def test_pixel_accounting_includes_healthy_warnings(self):
        area = np.full((3, 2), 8)
        hit = np.array([[8, 0], [0, 8], [0, 0]])
        s = Study(None, None, None, area, hit)
        m = np.array([[1, 0], [0, 0], [1, 0]], bool)
        np.testing.assert_array_equal(evaluate(s, m), [50, 50, 1, 1])

    def test_normalization_is_independent_of_other_queries(self):
        ref = np.arange(20).reshape(5, 4)
        query = np.array([[1, 2, 3, 4], [100, 200, 300, 400]])
        np.testing.assert_allclose(
            standardize(ref, query)[:1], standardize(ref, query[:1])
        )
        self.assertTrue(np.isfinite(standardize(np.zeros_like(ref), query)).all())

    def test_select_width_from_synthetic_examples_only(self):
        from normal_parts.site_swap_calibration import choose

        validation = np.zeros((1, 256), "f")
        validation[0, 0] = 1
        edited = np.zeros((1, 1, 16, 16), "f")
        edited[0, 0, 4:12, 4:12] = 0.95
        masks = edited[0].reshape(1, -1) > 0
        width, quality = choose([(edited.reshape(1, 1, -1), masks)], validation, 0)
        self.assertEqual(quality[0], 0)
        self.assertGreater(quality.max(), 0)
        self.assertGreater(width, 1)

    def test_patch_memory_agrees_with_direct_search(self):
        from normal_parts.site_swap_memory import Memory

        rng = np.random.default_rng(42)
        bank = rng.normal(size=(11, 4, 6)).astype("f")
        q = rng.normal(size=(2, 4, 6)).astype("f")
        model = Memory.learn(bank)
        exact = np.sqrt(
            np.mean(((bank[None] - q[:, None]) / model.scale) ** 2, axis=-1)
        )
        expected = np.sort(exact, axis=1)[:, [0, 3, 5]].transpose(0, 2, 1)
        np.testing.assert_allclose(model.distances(q), expected, rtol=1e-5)

    def test_agreement_counts_distinct_widths_only(self):
        from normal_parts.site_swap_calibration import predictions

        val = np.full((2, 256), 0.5, "f")
        test = np.zeros((2, 256), "f")
        test[0, 100] = 1
        test[1] = 1
        masks = predictions(val, test, 1)
        np.testing.assert_array_equal(masks[-2], masks[0])
        self.assertTrue(masks[0][0, 100])
        self.assertFalse(masks[-1][0].any())
        self.assertTrue(masks[-1][1].all())
