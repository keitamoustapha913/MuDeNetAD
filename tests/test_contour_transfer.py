import unittest

import numpy as np

from normal_parts.cohort_outline_check import OUTPUT as PRIOR
from normal_parts.cohort_results import ARCHIVE, read
from normal_parts.contour_transfer import component, features, fit, predict, samples
from normal_parts.contour_transfer_check import OUTPUT
from normal_parts.contour_transfer_results import mean, verify


class ContourTest(unittest.TestCase):
    def test_overlap_wins_over_size(self):
        field = np.zeros((20, 20))
        field[:10] = 2
        field[13:16, 13:16] = 1
        seed = np.zeros_like(field, dtype=bool)
        seed[14, 14] = True
        self.assertEqual(component(field, seed).sum(), 9)
        self.assertFalse(component(field, seed, 1).any())

    def test_empty_or_no_context(self):
        im = np.zeros((32, 32, 3), np.uint8)
        for state in (True, False):
            mask = np.full((32, 32), state)
            self.assertIsNone(features(im, mask))
            self.assertFalse(predict(None, im, mask).any())

    def test_repeatable(self):
        im = np.full((96, 96, 3), 120, np.uint8)
        rows = samples([im, im], 12)
        np.testing.assert_array_equal(rows, samples([im, im], 12))
        mask = np.zeros(im.shape[:2], bool)
        mask[:20, :30] = True
        out = predict(fit(rows, 42, steps=2), im, mask)
        self.assertEqual(out.shape, mask.shape)
        np.testing.assert_array_equal(out, predict(fit(rows, 42, steps=2), im, mask))

    def test_replay(self):
        data = read(ARCHIVE)
        records = read(OUTPUT)
        previous = read(PRIOR)
        self.assertEqual(set(records), {"42", "7"})
        for seed, r in records.items():
            verify(data[seed]["second"], r, previous[seed])
            self.assertEqual(sum(len(d["validation"]) for d in r.values()), 156)
            for d in r.values():
                del d["validation"][0][-1]
                break
            with self.assertRaises(ValueError):
                verify(data[seed]["second"], r, previous[seed])

    def test_equal_weight(self):
        self.assertEqual(mean([[1, [0, 0]], [20, [20, 20]]])[0], 50)
