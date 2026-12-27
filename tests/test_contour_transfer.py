import unittest

import numpy as np

from normal_parts.cohort_outline_check import OUTPUT as PRIOR
from normal_parts.cohort_results import ARCHIVE, read
from normal_parts.contour_transfer import (
    component,
    features,
    fit,
    predict,
    reconnect,
    samples,
)
from normal_parts.contour_transfer_check import BRIDGE, OUTPUT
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

    def test_short_gap_and_no_weak_seed(self):
        field = np.full((5, 15), -5.0)
        field[2] = [1, 1, -1, -1, 1, 1, -1, -1, -1, -1, -1, 1, 1, 1, 1]
        mask = np.zeros_like(field, bool)
        mask[2, 0] = True
        self.assertEqual(reconnect(field, mask).sum(), 8)
        self.assertFalse(reconnect(field, field == -1).any())
        field[2, 2] = -3
        self.assertEqual(reconnect(field, mask).sum(), 2)

    def test_matching_experiments(self):
        initial, bridged = read(OUTPUT), read(BRIDGE)
        data, previous = read(ARCHIVE), read(PRIOR)
        self.assertEqual(initial.keys(), bridged.keys())
        for seed, record in bridged.items():
            verify(data[seed]["second"], record, previous[seed])
            for n, r in record.items():
                reference = initial[seed][n]
                self.assertEqual(
                    [v[:3] for v in r["validation"]],
                    [v[:3] for v in reference["validation"]],
                )
                for k, row in r["test"].items():
                    self.assertEqual(row[:3], reference["test"][k][:3])

    def test_only_selected_outlines_change(self):
        from normal_parts.cohort_outline_results import current as original
        from normal_parts.contour_transfer_results import current
        from normal_parts.five_product_audit import audit

        for seed, selected in read(PRIOR).items():
            old, new = original(seed), current(seed)
            changes = {
                (n, k) for n, d in old.items() for k, v in d.items() if new[n][k] != v
            }
            self.assertEqual(changes, {(n, k) for n, d in selected.items() for k in d})
            for n, k in changes:
                t, h, p = new[n][k]
                _, before, area = old[n][k]
                self.assertGreater(h * (t + area), before * (t + p))
            self.assertTrue(all(result[-1] for _, _, result in audit(new)))
