import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.site_twin import Twin, independent, normalize


class TwinTest(unittest.TestCase):
    def setUp(self):
        span = SimpleNamespace(
            limits=(np.array([57, 85]), 7, 2.4), weak=1.0, dense=(None, None, None, 19)
        )
        self.model = Twin(span, None, None, (59, 16, 27, 19), (0, 9, 13, 31))
        y, x = np.mgrid[:49, :106]
        self.axes = np.stack([np.stack([x * 2 + 10, y + i * 60], -1) for i in range(3)])
        self.prior = np.zeros((180, 240), bool)
        self.prior[20:30, 130:160] = True
        self.scores = np.array([3.0, 3.0, 1.5])
        self.labels = np.array([8.0, 8.0, -8.0])

    def test_extra_length_marks_both_interchangeable_parts(self):
        m = self.model.repair(
            self.prior,
            self.scores,
            np.array([85, 85, 57]),
            self.axes,
            self.labels,
            inventory=True,
        )
        self.assertTrue(m[24, 30] and m[84, 30])
        self.assertFalse(m[144, 30])
        order = [2, 0, 1]
        perm = self.model.repair(
            self.prior,
            self.scores[order],
            np.array([57, 85, 85]),
            self.axes[order],
            self.labels[order],
            inventory=True,
        )
        np.testing.assert_array_equal(m, perm)

    def test_same_object_cannot_count_twice(self):
        axes = self.axes.copy()
        axes[2] = axes[0]
        m = self.model.repair(
            self.prior,
            self.scores,
            np.array([85, 57, 85]),
            axes,
            self.labels,
            inventory=True,
        )
        self.assertIs(m, self.prior)
        self.assertFalse(independent([m, m]))

    def test_duplicate_lengths_mark_only_excess_intervals(self):
        m = self.model.repair(
            self.prior, self.scores, np.array([85, 85, 85]), self.axes, self.labels
        )
        self.assertTrue(m[24, 170] and m[84, 170])
        self.assertFalse(m[24, 60] or m[144, 170])

    def test_strong_disagreement_keeps_prior(self):
        m = self.model.repair(
            self.prior, self.scores, np.array([85, 85, 85]), self.axes, -self.labels
        )
        self.assertIs(m, self.prior)

    def test_ordinary_pair_keeps_prior(self):
        m = self.model.repair(
            self.prior, self.scores, np.array([57, 85, 1]), self.axes, self.labels
        )
        self.assertIs(m, self.prior)

    def test_no_span_or_no_warning(self):
        self.assertIsNone(Twin.learn(None, [], 42))
        empty = np.zeros_like(self.prior)
        self.assertTrue(all(x is empty for x in self.model.options(None, empty)))

    def test_alignment_ignores_brightness_offset(self):
        a = np.arange(100).reshape(10, 10)
        np.testing.assert_allclose(normalize(a), normalize(a + 13))
        self.assertFalse(normalize(np.ones_like(a)).any())

    def rescan(self, lengths=(1, 57, 55), logits=(-6.0, -6.0), match=0.8, axes=None):
        from unittest.mock import patch

        wide = np.full((2, 2), match), self.axes[:2] if axes is None else axes, None
        with (
            patch("normal_parts.site_twin.align", return_value=wide) as search,
            patch("normal_parts.site_twin.predict", return_value=np.array(logits)),
        ):
            results = self.model.reorient(
                None, self.prior, np.array([3, 2, 0]), np.array(lengths), self.axes
            )
            self.assertTrue(search.call_args.kwargs["wide"])
            return results

    def test_recover_both_directions_even_if_previous_outline_is_wrong(self):
        self.prior[:] = False
        self.prior[155:, :10] = True
        a, b = self.rescan()
        self.assertTrue(b[24, 170] and b[84, 170])
        self.assertFalse((b & self.prior).any())
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(
            b, self.rescan((57, 1, 55), axes=self.axes[1::-1])[1]
        )

    def test_require_measured_length_in_predicted_group(self):
        for other in (35, 85):
            a, b = self.rescan((1, other, 55))
            self.assertIsNot(a, self.prior)
            self.assertIs(b, self.prior)

    def test_rescan_rejects_normal_uncertain_or_overlapping_pair(self):
        for kwargs in (
            {"logits": (6.0, -6.0)},
            {"logits": (-0.3, -6.0)},
            {"match": 0.2},
            {"axes": self.axes[[0, 0]]},
        ):
            self.assertTrue(all(x is self.prior for x in self.rescan(**kwargs)))

    def test_no_search_for_ambiguous_count_or_complete_endpoints(self):
        for scores, lengths in [
            ([3, 2, 2], [1, 57, 57]),
            ([3, 0.5, 0], [1, 57, 57]),
            ([3, 2, 0], [57, 57, 1]),
        ]:
            result = self.model.reorient(
                None, self.prior, np.array(scores), np.array(lengths), None
            )
            self.assertTrue(all(x is self.prior for x in result))
