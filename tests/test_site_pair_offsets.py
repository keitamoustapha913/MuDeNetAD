import unittest

import numpy as np
import torch

from normal_parts import site_pair_offsets as offsets


class PairOffsetsTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.array(
            [[10, 20, 20, 40, 800, 20, 40], [110, 20, 20, 40, 800, 120, 40]], float
        )
        self.image = np.zeros((80, 140), "i")
        self.image[20:60, 10:30] = 1
        self.image[20:60, 110:130] = 1
        self.image[43:46, 30:110] = 2
        self.palette = np.array([0, 1, 0])
        self.keep = np.array([False, False, True])

    def test_offsets_follow_link_and_ignore_translation(self):
        def extract(im, r):
            return offsets.features(im, r, self.palette, self.keep)

        base = extract(self.image, self.rows)
        np.testing.assert_allclose(base[:, 0], 4)
        shifted = self.rows.copy()
        shifted[:, [1, 6]] += 7
        np.testing.assert_allclose(
            extract(np.roll(self.image, 7, axis=0), shifted), base
        )
        self.image[:, 30:40] = 0
        self.assertTrue(np.isnan(extract(self.image, self.rows)).all())

    def test_band_follows_pair(self):
        self.rows[1, 6] += 20
        mask = offsets.band(self.image.shape, self.rows, [-4, 4], 5)
        self.assertTrue(mask[50, 70])
        self.assertFalse(mask[35, 70])
        self.assertFalse(mask[:, :30].any())
        self.assertFalse(mask[:, 111:].any())

    def test_opposite_prediction_is_independent_of_other_queries(self):
        train = np.zeros((21, 2, 5))
        train[:, :, 0] = np.arange(-10, 11)[:, None]
        query = train[[2, 18]].copy()
        query[0, 1, 0] = 8
        rng = torch.random.get_rng_state()
        expected = offsets.predict(train, query, 42)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        np.testing.assert_allclose(expected[0], [-8, 8], atol=0.5)
        query[1] *= 100
        np.testing.assert_allclose(offsets.predict(train, query, 42)[0], expected[0])

    def test_missing_evidence_declines_review(self):
        self.image[self.image == 2] = 0
        self.assertEqual(
            offsets.review(
                [self.image[None]] * 3,
                [self.rows[None]] * 3,
                self.palette,
                self.keep,
                3,
            ),
            {},
        )

    def test_learns_paired_positions_from_healthy_examples(self):
        def link(left, right):
            im = self.image.copy()
            im[:, 30:110] = 0
            im[39 + left : 42 + left, 30:70] = 2
            im[39 + right : 42 + right, 70:110] = 2
            return im

        train = np.stack([link(i, i) for i in range(-10, 11)])
        test = np.stack([link(4, 4), link(-8, 8), link(8, -8)])
        test[2, :, 30:40] = 0
        parts = [train, train[::2], test]
        rows = [np.repeat(self.rows[None], len(x), axis=0) for x in parts]
        changes = offsets.review(parts, rows, self.palette, self.keep, 3)
        self.assertEqual(set(changes), {(1, 2), (1, 3)})
        self.assertTrue(changes[1, 2][40, 70])
