import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts.mobile_counts import discover, masks, patches, penalty, train_detector
from normal_parts.mobile_counts_results import merge


class MobileCountsTest(unittest.TestCase):
    def test_mobile_discovery_rejects_stationary_marks(self):
        images = np.zeros((8, 96, 120), "B")
        for i, im in enumerate(images):
            for x in (24, 72):
                cv.circle(im, (x, 24 + 40 * (i % 2)), 6, 200, -1)
        self.assertEqual(discover(images)[4], 2)
        self.assertEqual(discover(images[:1].repeat(8, axis=0)), (0,))

    def test_no_training_proposals(self):
        state = torch.get_rng_state()
        self.assertIsNone(
            train_detector(np.zeros((8, 64, 64), "B"), (1, 1, 80, 6, 2, 20), 42)
        )
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_patch_centers(self):
        im = np.arange(32 * 32, dtype="f").reshape(1, 32, 32)
        result = patches(im, np.array([[[13, 16, 1], [14, 17, 1]]]))
        self.assertEqual(tuple(result.shape), (1, 2, 25, 25))
        self.assertEqual(result[0, 0, 12, 12], im[0, 16, 13] / 128 - 1)

    def test_wrong_mix_with_same_total(self):
        p = np.array([[0.999, 0.001], [0.001, 0.999]] * 2)
        self.assertEqual(penalty(p), 0)
        p[0] = p[1]
        self.assertGreater(penalty(p), 6)
        self.assertEqual(penalty(p), penalty(p[::-1, ::-1]))
        with self.assertRaises(ValueError):
            penalty(p[:3])

    def test_masks_and_guard(self):
        data = (
            None,
            None,
            {"threshold": 1, "classes": 2, "penalty": 2},
            np.array([[2, 2], [95, 95]]),
            3,
            2,
        )
        a = np.array([[15, 40, 5], [35, 40, 5], [55, 40, 5], [75, 40, 5], [95, 40, 4]])
        prob = np.array(
            [[0.99, 0.01], [0.01, 0.99], [0.99, 0.01], [0.01, 0.99], [0.01, 0.99]]
        )

        def run():
            return masks((110, 110), a, prob, (1, 1, 50, 3, 4, 20), data)

        all_parts, typed, guarded = run()
        self.assertGreater(all_parts.sum(), typed.sum())
        np.testing.assert_array_equal(typed, guarded)
        a[4, 2] = 0
        self.assertFalse(any(m.any() for m in run()))
        prob[0] = prob[1]
        direct, typed, guarded = run()
        self.assertFalse(direct.any())
        self.assertTrue(guarded.any())
        a[3, 2] = 0
        self.assertTrue(run()[1].any())
        self.assertFalse(run()[2].any())

    def test_replay_preserves_existing_predictions(self):
        base = {"x": (4, [[1, 2]])}
        record = {
            "proposal": [0.7],
            "fit": {},
            "images": {"x": [4, [[1, 3], [2, 4], [0, 0]]]},
        }
        self.assertEqual(merge(base, record)["x"][1], [[1, 2]] * 4)
        record["images"]["x"][1][-1] = [1, 3]
        with self.assertRaises(ValueError):
            merge(base, record)

    def test_unequal_assignment_is_permutation_invariant(self):
        p = np.array([[0.999, 0.001], [0.001, 0.999], [0.001, 0.999]])
        self.assertEqual(penalty(p, [1, 2]), 0)
        self.assertEqual(penalty(p[::-1, ::-1], [2, 1]), 0)
        self.assertGreater(penalty(p, [2, 1]), 6)
        for bad in ([2, 2], [3, 0], [3], [1.5, 1.5]):
            with self.assertRaises(ValueError):
                penalty(p, bad)

    def test_extra_minority_part(self):
        info = {"threshold": 1, "classes": 2, "expected": [1, 3], "penalty": 1}
        cal = (None, None, info, np.array([[2, 2], [110, 90]]), 3, 2)
        pts = np.array([[15 + 20 * i, 30, 5] for i in range(5)])
        p = np.eye(2)[[0, 1, 1, 1, 0]]
        _, typed, guard = masks((100, 120), pts, p, (1, 1, 50, 3, 4, 20), cal)
        self.assertEqual(typed[30, 15::20].tolist()[:5], [1, 0, 0, 0, 1])
        np.testing.assert_array_equal(guard, typed)

    def test_selection_rejects_collapsed_assignments(self):
        from unittest.mock import patch

        from normal_parts.mobile_counts import fit_types

        rows = np.zeros((12, 3, 25, 25))

        def fake(crops, k, classes, seed, expected, *, normalize):
            ids = [1, 0, 1] if expected == [1, 2] else [0] * 3
            return lambda x: np.tile(np.eye(classes)[ids], (len(x), 1, 1))

        with patch("normal_parts.mobile_counts.train_types", side_effect=fake):
            scores, counts, _, _, _ = fit_types(rows, rows, 3, 42)
        self.assertEqual(scores[3], 0)
        self.assertEqual(counts, [1, 2])
        with patch(
            "normal_parts.mobile_counts.train_types",
            side_effect=lambda a, k, n, s, e, **kw: lambda x: np.zeros((12, k, n)),
        ):
            self.assertIsNone(fit_types(rows, rows, 3, 42))

    def test_retry_uses_normalized_inputs(self):
        from unittest.mock import patch

        from normal_parts.mobile_counts import fit_types

        rows = np.zeros((12, 3, 25, 25))

        def restart(crops, k, classes, seed, expected, *, normalize):
            ids = [1, 0, 1] if normalize and expected == [1, 2] else [0] * 3
            return lambda x: np.tile(np.eye(classes)[ids], (len(x), 1, 1))

        with patch("normal_parts.mobile_counts.train_types", side_effect=restart):
            scores, counts, _, _, _ = fit_types(rows, rows, 3, 42)
        self.assertEqual(counts, [1, 2])
        self.assertEqual(scores["1+2"], 0)
        self.assertEqual(scores["1+2 normalized"], 1)
