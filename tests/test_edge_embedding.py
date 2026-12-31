import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import edge_embedding as ee
from normal_parts import edge_embedding_results as results


class LocalDistributionTests(unittest.TestCase):
    def test_distance_matches_direct_covariance_and_partial_tiles(self):
        gen = torch.Generator().manual_seed(7)
        data = torch.randn(6, 5, 7, 3, generator=gen, dtype=torch.double)
        params = ee.fit_local(data, 3)
        query = torch.randn(5, 7, 3, generator=gen, dtype=torch.double)
        observed = ee.distance(query, params)
        # Reconstruct each neighborhood with explicit edge replication.
        groups = {}
        for y in (0, 3):
            for x in (0, 3, 6):
                samples = torch.cat(
                    [
                        data[:, min(i, 4), min(j, 6)]
                        for i in range(y, y + 3)
                        for j in range(x, x + 3)
                    ]
                )
                groups[y, x] = samples.mean(0), torch.cov(samples.T, correction=0)
        ridge = torch.stack([c.diag() for _, c in groups.values()]).mean() * 0.01
        for y, x in np.ndindex(5, 7):
            mu, cov = groups[y // 3 * 3, x // 3 * 3]
            diff = query[y, x] - mu
            expected = diff @ torch.linalg.solve(
                cov + ridge * torch.eye(3, dtype=torch.double), diff
            )
            self.assertAlmostEqual(observed[y, x] ** 2, expected.item(), places=9)

    def test_identical_references_and_location(self):
        z = torch.zeros(6, 6, 2)
        z[3:] = 1
        params = ee.fit_local([z, z], 3)
        np.testing.assert_array_equal(ee.distance(z, params), 0)
        changed = z.clone()
        changed[1, 2] = 1
        d = ee.distance(changed, params)
        self.assertEqual(np.count_nonzero(d), 1)
        self.assertGreater(d[1, 2], 0)
        with self.assertRaises(ValueError):
            ee.distance(z[:5], params)

    def test_missing_data_or_changed_grid(self):
        with self.assertRaises(ValueError):
            ee.fit_local([])
        with self.assertRaises(ValueError):
            ee.fit_local([torch.zeros(3, 3, 2), torch.zeros(4, 3, 2)])
        with self.assertRaises(ValueError):
            ee.limits([])

    def test_reference_limit_and_nested_masks(self):
        ref = np.full((24, 25), 10, dtype="f")
        limits = ee.limits([ref, ref - 1])
        self.assertIsNone(ee.candidate(ref, limits, (71, 73)))
        ref[7:17, 7:17] = 50
        _, (narrow, wide) = ee.candidate(ref, limits, (71, 73))
        self.assertEqual(narrow.shape, (71, 73))
        self.assertTrue(narrow[36, 36])
        self.assertTrue((~narrow | wide).all())
        self.assertGreater(wide.sum(), narrow.sum())

    def test_prediction_preserves_previous_mask(self):
        from pathlib import Path

        with (
            patch.object(ee, "fit_local", return_value=None),
            patch.object(ee, "limits", return_value=np.ones(2)),
        ):
            predict = ee.learn(Path("unused"), None)
        mask = np.ones((5, 5), bool)
        self.assertIs(predict(None, mask), mask)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.base = {"a": (12, [[0, 0]]), "b": (12, [[3, 5]])}
        self.record = {
            "limits": [20, 10],
            "images": {k: [[22, 14], [[12, 3, 4], [12, 7, 9]]] for k in self.base},
        }

    def test_replay_preserves_nonempty_and_rejects_ties(self):
        out = results.compare(self.base, self.record)
        self.assertEqual(out["b"][1], [[3, 5]] * (len(results.METHODS) + 1))
        self.assertEqual(out["a"][1][1:4], [[3, 4], [3, 4], [7, 9]])
        self.record["images"]["a"][0][0] = 20
        self.assertEqual(results.compare(self.base, self.record)["a"][1][2], [0, 0])

    def test_guarded_prediction_requires_both_scales_and_broad_margin(self):
        for peaks, expected in (
            ([20, 14], [0, 0]),
            ([22, 12.5], [0, 0]),
            ([22, 13], [7, 9]),
        ):
            self.record["images"]["a"][0] = peaks
            self.assertEqual(
                results.compare(self.base, self.record)["a"][1][-1], expected
            )

    def test_invalid_archive(self):
        self.record["images"]["a"][1][1] = [12, 2, 9]
        with self.assertRaises(ValueError):
            results.compare(self.base, self.record)


class AgreementTests(unittest.TestCase):
    def test_single_alarm_and_two_different_outlines(self):
        empty = np.zeros((3, 3), bool)
        first = np.eye(3, dtype=bool)
        second = np.ones_like(first)
        predictors = {"42": lambda im, old: first, "7": lambda im, old: empty}
        self.assertIs(ee.consensus(predictors, 42)(None, empty), empty)
        predictors["7"] = lambda im, old: second
        self.assertIs(ee.consensus(predictors, 42)(None, empty), first)
        self.assertIs(ee.consensus(predictors, 7)(None, empty), second)
        self.assertIs(ee.consensus(predictors, 7)(None, first), first)

    def test_archived_agreement(self):
        base = {"x": (4, [[0, 0]])}
        alarm = {
            "limits": [20, 10],
            "images": {"x": [[30, 15], [[4, 1, 1], [4, 2, 2]]]},
        }
        records = {"42": alarm, "7": {"limits": [20, 10], "images": {}}}
        self.assertEqual(results.consensus_rows(base, records, 42)["x"][1][-1], [0, 0])
        records["7"] = alarm
        self.assertEqual(results.consensus_rows(base, records, 42)["x"][1][-1], [2, 2])
