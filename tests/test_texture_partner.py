import unittest

import numpy as np

from normal_parts.path_quantiles import fit
from normal_parts.texture_occupancy_results import _partners, using_partners
from normal_parts.texture_partner import association, observation, runner_up
from normal_parts.texture_partner_results import replace, single
from tests.test_row_partner import example


class TexturePartnerTests(unittest.TestCase):
    def test_strict_mutual_majorities_allow_noisy_permutations(self):
        samples = [example(0, 2), example(1, 0), example(2, 1)] * 3 + [example(0, 0)]
        result = association(*zip(*samples))
        self.assertEqual(result[3, 0, 0], 2)
        self.assertEqual(result[3, 1, 0], 1)

    def test_ties_and_nonreciprocal_votes_abstain(self):
        for examples in (
            [example(0, 2), example(0, 1)],
            [example(0, 2)] * 2 + [example(1, 2)],
        ):
            self.assertIsNone(association(*zip(*examples)))

    def test_center_is_projected_to_inner_edge(self):
        views = [
            (None, 30, np.array([20.0, 40.0]), np.array([1.0, 0.2]), None),
            (None, 30, np.array([120.0, 50.0]), np.array([-1.0, 0.1]), None),
        ]
        crop = 36, np.zeros((100, 80, 3), "B")
        path = np.arange(160), np.full(160, 84.5), 10.0
        ends, tracks, strip = observation(crop, path, views)
        np.testing.assert_allclose(ends[:, 1:].mean(1), [42, 49.9])
        np.testing.assert_array_equal(tracks[0][0], [42.0, 42.0])
        self.assertEqual(strip.sum(), 400)
        np.testing.assert_allclose(
            observation(crop, path, views, False)[0][:, 1:].mean(1), [40, 50]
        )
        self.assertIsNone(observation(crop, None, views))
        self.assertIsNone(observation(crop, path, []))

    def test_archive_context_resets_after_failure(self):
        self.assertIsNone(_partners.get())
        with using_partners({"a": 1}):
            with self.assertRaises(RuntimeError), using_partners({"b": 2}):
                self.assertEqual(_partners.get(), {"b": 2})
                raise RuntimeError
            self.assertEqual(_partners.get(), {"a": 1})
        self.assertIsNone(_partners.get())

    def test_missing_control_is_rejected(self):
        with self.assertRaises(ValueError):
            replace({"a": {"projected": {}}}, "projected")

    def test_strongest_second_score_across_either_end(self):
        self.assertEqual(runner_up([[3, 5, 1], [4, 8, 2]]), 4)

    def test_keep_ties_and_discard_ambiguous_proposals_only(self):
        record = {
            s: {
                "second_limit": 1.0,
                "second": {"a": 1.0, "b": 2.0},
                **{k: {"a": 3, "b": 4} for k in ("images", "conditional", "outlines")},
            }
            for s in ("42", "7")
        }
        filtered = single(record)
        for seed in record:
            for field in ("images", "conditional", "outlines"):
                self.assertEqual(filtered[seed][field], {"a": 3})
                self.assertEqual(record[seed][field]["b"], 4)
        record["42"]["second"]["a"] = float("nan")
        with self.assertRaises(ValueError):
            single(record)
        del record["42"]["second"]["a"]
        with self.assertRaises(ValueError):
            single(record)

    def test_invalid_quantile_bounds(self):
        for tail in (0.0, 0.5, float("nan")):
            with self.assertRaises(ValueError):
                fit(np.array([2]), np.array([0]), np.zeros((1, 17)), 42, tail=tail)
