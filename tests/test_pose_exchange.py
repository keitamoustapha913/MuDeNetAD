import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from normal_parts import pose_exchange as pe
from normal_parts.pose_transfer import scene, summarize


def observation(types, strength=1.0, offset=0):
    return [
        (
            kind,
            strength,
            np.array([10, 12 + 20 * i + offset]),
            np.array([1.0, 0.0]),
            None,
        )
        for i, kind in enumerate(types)
    ]


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        self.inventory = (0, 0, 1, 2)
        self.row = {s: observation((0, 0, 1, 1)) for s in pe.SEEDS}
        self.model = pe.Exchange.fit(self.inventory, np.array([20, 40, 60]), 8, [])
        self.blank = np.zeros((90, 90), bool)

    def test_only_one_for_one_swaps(self):
        expected = Counter(self.inventory)
        for types in [(0, 0, 1), (0, 0, 1, 1, 2), (0, 0, 0, 0), (2, 0, 1, 0)]:
            self.assertIsNone(pe.substitution(expected, observation(types)))
        self.assertEqual(pe.substitution(expected, observation((0, 1, 1, 0))), (1, 2))

    def test_interchangeable_parts_mark_both_extensions(self):
        mask = self.model.predict(self.row, self.blank, 42)
        self.assertTrue(mask[52, 60] and mask[72, 60])
        self.assertFalse(mask[52, 20] or mask[32, 60])
        self.assertIs(self.model.predict({}, mask, 42), mask)

    def test_disagreeing_categories_or_spatial_evidence(self):
        self.row[7] = observation((0, 0, 2, 2))
        self.assertIs(
            self.model.predict(self.row, self.blank, 42, spatial=False), self.blank
        )
        self.row[7] = observation((0, 0, 1, 1), offset=10)
        self.assertIs(self.model.predict(self.row, self.blank, 42), self.blank)
        self.assertTrue(
            self.model.predict(self.row, self.blank, 42, spatial=False).any()
        )

    def test_healthy_disagreement_sets_strict_floor(self):
        model = pe.Exchange.fit(self.inventory, self.model.sizes, 8, [self.row])
        self.assertIs(model.predict(self.row, self.blank, 42), self.blank)

    def test_normal_silhouettes_veto_a_swap(self):
        class Direction:
            def orient(_, image, row):
                return row

        with (
            patch.object(pe.extent_sets, "proposals", return_value=[]),
            patch.object(pe, "groups", return_value=[(k, []) for k in self.inventory]),
        ):
            choices = pe.variants(
                np.zeros((90, 90, 3), "B"), self.row, self.model, Direction()
            )
        self.assertTrue(choices["oriented"][7].any())
        self.assertFalse(choices["confirmed"][7].any())

    def test_annotations_have_no_effect_on_rendered_input(self):
        image, truth = scene(302, (100, 130, 130, 159), (130, 100))
        same, empty = scene(302, (100, 130, 130, 159))
        np.testing.assert_array_equal(image, same)
        self.assertTrue(truth.any())
        self.assertFalse(empty.any())

    def test_mean_dice_includes_completely_missed_photos(self):
        mask = ~self.blank
        a = {"m": dict.fromkeys(pe.SEEDS, mask)}
        b = {"m": dict.fromkeys(pe.SEEDS, self.blank)}
        g = summarize([(a, mask), (b, mask)])["m"][42]
        self.assertEqual(g, {"alarms": 1, "overlap": 1, "mean_dice": 50.0})

    def test_long_part_samples_far_end_from_the_image(self):
        def net(x):
            self.assertEqual(x.shape[1:], (1, 17, 18))
            return x.mean((1, 2, 3))

        direction = pe.Direction(
            np.array([100.0, 160.0]), np.zeros((2, 17, 60), "f"), {42: net}
        )
        q = observation([1])[0]
        result = direction.align(np.zeros((250, 250), "B"), q, 42)
        self.assertEqual(result[0], 1)
        self.assertTrue(np.isfinite(result[2]).all())

    def test_revision_requires_a_comparable_existing_outline(self):
        from normal_parts.pose_exchange_check import compare

        record = {"k": {"42": [200, 100, 150], "7": [200, 92, 155]}}
        for area in (0, 75, 76, 150, 299, 300, 1000):
            old = [0, area]
            result = compare({"k": (200, [old])}, record, 42)["k"][1][-1]
            self.assertEqual(result, [100, 150] if 75 < area < 300 else old)
        with self.assertRaises(ValueError):
            compare({"k": (100, [[0, 150]])}, record, 7)

    def test_revision_requires_independent_evidence_for_the_same_lengths(self):
        model = pe.Revision(lambda image: self.row, self.model, None)
        with (
            patch.object(pe.extent_sets, "proposals", return_value=[]),
            patch.object(pe, "groups", return_value=[(0, []), (0, [])]),
        ):
            self.assertEqual(model.candidates(None), {})
        self.assertIs(model.predict(None, self.blank, 42), self.blank)


class ConfidenceTests(unittest.TestCase):
    def setUp(self):
        self.row = {s: observation((0, 0), strength=3) for s in pe.SEEDS}
        self.row[42].extend(observation((1,), strength=-1))

    def test_midpoint_requires_separated_healthy_scores(self):
        self.assertEqual(pe.confidence_limits([self.row], 2), {42: 1.0})
        uncertain = {s: observation((0, 1), strength=-2) for s in pe.SEEDS}
        self.assertEqual(pe.confidence_limits([self.row, uncertain], 2), {})

    def test_weak_unmatched_proposal_only_removed_from_swap_decision(self):
        self.assertIsNone(pe.evidence((0, 1), self.row))
        result = pe.reconcile(self.row, 2, {42: 1})
        self.assertEqual(pe.evidence((0, 1), result), ((0, 1), 3))
        self.assertEqual(len(self.row[42]), 3)

    def test_preserve_confident_or_shared_surplus(self):
        for limits in ({}, {42: -1}, {42: -2}):
            self.assertIs(pe.reconcile(self.row, 2, limits), self.row)
        self.row[7].extend(observation((1,), strength=-2))
        self.assertIs(pe.reconcile(self.row, 2, {42: 1, 7: 1}), self.row)
