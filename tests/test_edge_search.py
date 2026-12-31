import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from normal_parts import edge_search as search
from normal_parts.edge_search_results import validate_areas


class EdgeSearchTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((13, 14), bool)
        self.data = {
            k: {s: np.full((5, 5), v, "f") for s in ("42", "7")}
            for k, v in (("reserve/0", 1), ("cal/0", 3), ("good/0", 80))
        }

    def test_reference_groups_cannot_calibrate_themselves(self):
        z = search.adjusted(self.data)
        np.testing.assert_allclose(z["reserve/0"]["42"], 0.25)
        np.testing.assert_allclose(z["cal/0"]["7"], 1.5)
        np.testing.assert_allclose(z["good/0"]["7"], 80 / 3)
        with self.assertRaises(ValueError):
            search.background({"cal/0": self.data["cal/0"]})

    def test_threshold_ignores_test_scores(self):
        limits = search.calibration(self.data, {"surface": self.mask})
        np.testing.assert_array_equal(limits["surface"]["7"][:, 0], [[1, 1], [3, 3]])

    def test_grid_clipping_is_independent_of_region_origin(self):
        mask = self.mask.copy()
        mask[:, :4] = False
        score = np.zeros((5, 5), "f")
        score[1, 2] = 4
        score[1, 3] = 2
        score[4, 4] = 3
        small, large = search.outlines(score, mask)
        self.assertTrue(small[3, 6])
        self.assertFalse(small[3, 9])
        self.assertTrue(large[3, 9])
        self.assertFalse(large[12, 12])
        self.assertFalse((small & ~large).any())
        self.assertFalse((large & ~mask).any())

    def test_excluded_peak_cannot_bleed_in(self):
        score = np.zeros((5, 5), "f")
        score[2, 2] = 200
        self.mask[6, 6] = False
        self.assertFalse(any(f.any() for f in search.maps(score, self.mask)))
        with self.assertRaises(ValueError):
            search.maps(score[1:], self.mask)

    def test_live_and_archived_decisions_agree(self):
        empty = np.zeros_like(self.mask)
        data = self.data
        records = search.collect(Path("."), {"full": self.mask}, data)
        with patch.object(search, "response", return_value=data["good/0"]) as response:
            predict = search.inspector(None, data, self.mask, 42, "agreement")
            self.assertIs(predict(None, self.mask), self.mask)
            response.assert_not_called()
            self.assertEqual(
                predict(None, empty).sum(),
                records["records"]["full"]["42"]["images"]["good/0"][1][0][3][1][1],
            )

    def test_reject_unequal_search_budgets(self):
        areas = dict(zip(search.MODES, [1, 1, 2, 2, 4], strict=True))
        record = {"p": {"records": dict.fromkeys(search.MODES), "areas": areas}}
        ref = {"p": {"areas": [1, 1, 2, 2], "size": 4}}
        validate_areas(record, ref)
        areas["matched"] = 2
        with self.assertRaises(ValueError):
            validate_areas(record, ref)

    def test_peak_diagnostic_distinguishes_coverage_hit_and_cutoff(self):
        from normal_parts.edge_peak import counts

        truth = np.zeros_like(self.mask)
        truth[6, 9] = True
        score = np.zeros((5, 5), "f")
        score[2, 3] = 2.0
        self.assertEqual(counts(score, truth, self.mask, 2.0).tolist(), [1, 1, 1, 0])
        self.assertEqual(counts(score, truth, self.mask, 1.0).tolist(), [1, 1, 1, 1])
        score[0, 0] = 4.0
        self.assertEqual(counts(score, truth, self.mask, 1.0).tolist(), [1, 1, 0, 0])
        self.mask[6, 9] = False
        self.assertEqual(counts(score, truth, self.mask, 1.0).tolist(), [1, 0, 0, 0])

    def test_repeat_checks_rejected_proposals_and_masks(self):
        from copy import deepcopy

        from normal_parts.edge_search_results import verify

        masks = {key: self.mask for key in search.MODES}
        reports = {"p": search.collect(Path("."), masks, self.data)}
        truth = {"p": {"good/0": 0}}
        other = deepcopy(reports)
        verify(reports, other, truth)
        first = other["p"]["records"]["matched"]["42"]["images"]["good/0"][1][0]
        first[2] += 1.0
        with self.assertRaisesRegex(ValueError, "evidence"):
            verify(reports, other, truth)

    def test_deployment_shares_weights_and_requests_only_normal_images(self):
        roots = [Path("one"), Path("two")]
        models = {"42": object(), "7": object()}
        discovered = {p: [self.mask] for p in roots}
        with (
            patch.object(
                search.shared_edges, "fit", return_value=(discovered, models)
            ) as train,
            patch.object(search, "regions", return_value={"expanded": self.mask}),
            patch.object(search, "observations", return_value=self.data) as load,
            patch.object(search, "response", return_value=self.data["good/0"]),
        ):
            checks = search.learn(iter(roots), 42)
            train.assert_called_once_with(tuple(roots))
            self.assertEqual(len(load.call_args_list), 2)
            for request in load.call_args_list:
                self.assertIs(request.args[1], models)
                self.assertEqual(request.kwargs, {"healthy_only": True})
            for p in roots:
                self.assertTrue(checks[p](None, np.zeros_like(self.mask)).any())

    def test_no_test_access_for_normal_reference(self):
        with patch.object(Path, "glob", return_value=[]) as glob:
            self.assertEqual(search.observations(Path("."), {}, healthy_only=True), {})
            self.assertEqual(glob.call_count, 2)
