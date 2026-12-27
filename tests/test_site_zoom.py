import unittest

import numpy as np
import torch

from normal_parts.peak_set import SCALES
from normal_parts.site_zoom import position_error, propose, supported
from normal_parts.site_zoom_centers import errors


def peaks(scale, k):
    rng = np.random.default_rng(16)
    rows = np.zeros((len(SCALES), 60, 21, 3))
    rows[..., 0] = np.sort(rng.normal(6, 0.5, rows.shape[:-1]), axis=2)[:, :, ::-1]
    rows[scale, :, :k, 0] += 8
    return rows


class ScaleTests(unittest.TestCase):
    def test_learn_scale_and_count_without_changing_random_state(self):
        state = torch.get_rng_state()
        for scale, k in [(2, 5), (8, 12)]:
            p = propose(peaks(scale, k))
            self.assertEqual((p.radius, p.count), (SCALES[scale], k))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_must_recur_on_separate_photos(self):
        rows = peaks(3, 6)
        rows[:, 1::2, :, 0] = 1
        self.assertIsNone(propose(rows))

    def test_incomplete_scale_cannot_win(self):
        rows = peaks(5, 4)
        rows[5, 1::2, -1, 0] = -1
        rows[np.arange(len(SCALES)) != 5, :, :, 0] = 1
        self.assertIsNone(propose(rows))
        self.assertEqual(propose(rows, complete=False).count, 4)

    def test_adjacent_radii_reinforce_only_the_same_count(self):
        scores = np.array([[4.0, -5.0], [-5.0, -5.0], [2.0, -5.0], [1.0, 4.0]])
        combined = supported(scores)
        self.assertGreater(combined[2, 0], combined[0, 0])
        self.assertEqual(combined[1, 0], 0)
        self.assertEqual(combined[0, 0], combined[3, 1])

    def test_restore_centers_and_match_different_order(self):
        centers = np.array([[[1.0, 5.0], [7.0, 8.0]]])
        resized = (centers[:, ::-1] + 0.5) * 0.8 - 0.5
        np.testing.assert_allclose(errors(centers, resized, 0.8), 0, atol=1e-8)

    def test_site_error_uses_independent_photos_and_matches_permutations(self):
        rows = np.zeros((8, 2, 3))
        rows[:, 1, 1] = 30
        rows[1::2] = rows[1::2, ::-1].copy()
        self.assertEqual(position_error(rows, 2), 0)
        rows[1::2, :, 2] += 5
        self.assertEqual(position_error(rows, 2), 5)

    def test_no_evidence(self):
        rows = peaks(4, 3)
        self.assertIsNone(propose(rows[:, :1]))
        for val in (0.0, -1.0, 1.0):
            rows[..., 0] = val
            self.assertIsNone(propose(rows))
