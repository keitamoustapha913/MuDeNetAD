import unittest

import numpy as np
import torch

from normal_parts import cohort as c
from normal_parts.cohort_check import challenge
from normal_parts.cohort_results import ranking, replay


class CohortTests(unittest.TestCase):
    def test_within_collection_never_exchanges_outer_context(self):
        x = torch.arange(3 * 5 * 24).reshape(3, 5, 24)
        order = torch.arange(4, -1, -1)
        y = c.exchange(x, order, True)
        torch.testing.assert_close(y[:, :, :16], x.flip(1)[:, :, :16])
        torch.testing.assert_close(y[:, :, 16:], x[:, :, 16:])
        z = c.exchange(x, torch.arange(14, -1, -1), False)
        torch.testing.assert_close(z[:, :, :16], x.flip((0, 1))[:, :, :16])
        torch.testing.assert_close(z[:, :, 16:], x[:, :, 16:])

    def test_shared_weights_and_local_statistics(self):
        rng = np.random.default_rng(42)
        banks = [rng.normal(i, 1, (128, 24)).astype("f") for i in [0, 5]]
        state = torch.get_rng_state()
        models = c.train(banks, 7, "scaled", steps=3)
        self.assertIs(models[0][0], models[1][0])
        self.assertFalse(torch.equal(models[0][1], models[1][1]))
        torch.testing.assert_close(state, torch.get_rng_state())
        repeat = c.train(banks, 7, "scaled", steps=3)
        np.testing.assert_array_equal(
            c.response(models[:1], banks[0]), c.response(repeat[:1], banks[0])
        )
        self.assertEqual(challenge(models[:1], np.ones_like(banks[0])), [0, 128, 128])

    def test_sparse_inference_matches_full(self):
        from normal_parts.rind import proposals

        rng = np.random.default_rng(7)
        x = rng.normal(size=(17, 19, 24)).astype("f")
        sub = rng.random(x.shape[:2]) > 0.85
        around = c.nearby(sub)
        pair = c.train([x.reshape(-1, 24)], 42, "mixed", steps=2)
        full = proposals(c.response(pair, x), sub)
        sparse = c.options(pair, sub, around, x[around])
        self.assertEqual(len(full), 3)
        for (v, a), (w, b) in zip(full, sparse, strict=True):
            self.assertAlmostEqual(v, w, places=5)
            np.testing.assert_array_equal(a, b)

    def test_tied_auroc_and_replay(self):
        rows = {"a": {"good/0": [0, 0, 0], "structural_anomalies/0": [5, 1, 1]}}
        data = {
            "a": {
                "comparison": [1, 2, 4],
                "limits": [2, 2, 2],
                "images": {
                    "good/0": [0, [1, 1, 3], [0, 2]],
                    "structural_anomalies/0": [5, [3, 3, 3], [3, 4]],
                },
            }
        }
        self.assertEqual(ranking(data["a"]["images"], "structural_anomalies"), 0.5)
        self.assertEqual(replay(rows, data), rows)
        self.assertEqual(
            replay(rows, data, alone=True)["a"]["structural_anomalies/0"], [5, 3, 4]
        )
        data["a"]["images"]["good/0"][2] = None
        with self.assertRaises(ValueError):
            replay(rows, data)


class MultiTests(unittest.TestCase):
    def test_select_strongest_relative_support(self):
        from normal_parts.multisurface import select

        limits = [[10, 20, 100], [20, 10, 20]]
        self.assertIsNone(select([[9, 18, 200], [15, 8, 35]], limits))
        self.assertEqual(select([[11, 18, 150], [15, 11, 35]], limits), 1)
        self.assertEqual(select([[11, 18, 150], [15, 11, 20]], limits), 0)

    def test_ranked_groups_disjoint(self):
        from normal_parts.habitat import focused_examples
        from normal_parts.multisurface import groups

        images = np.random.default_rng(42).integers(
            0, 255, (10, 32, 40, 3), dtype=np.uint8
        )
        first, sub, _, _ = focused_examples(images)
        banks = groups(images)
        self.assertEqual(len(banks), 4)
        np.testing.assert_array_equal(banks[0][0], first)
        np.testing.assert_array_equal(banks[0][1], sub)
        self.assertLessEqual(np.sum([m for _, m in banks], axis=0).max(), 1)

    def test_replay_does_not_use_truth_to_choose_surface(self):
        from normal_parts.multisurface_results import replay as rerank

        rows = {"a": {"x": [10, 0, 0], "y": [10, 4, 5]}}
        opts = [
            [[1, 1, 1], None],
            [[3, 3, 4], [5, 7]],
            [[3, 3, 6], [1, 8]],
            [[1, 1, 1], None],
        ]
        data = {
            "a": {
                "limits": [[2, 2, 2]] * 4,
                "images": {"x": [10, opts], "y": [10, opts]},
            }
        }
        self.assertEqual(rerank(rows, data, 1), rows)
        self.assertEqual(rerank(rows, data, 2)["a"]["x"], [10, 5, 7])
        self.assertEqual(rerank(rows, data, 4)["a"], {"x": [10, 1, 8], "y": [10, 4, 5]})
        opts[2][1] = None
        with self.assertRaises(ValueError):
            rerank(rows, data, 1)

    def test_second_matches_independent_group_extraction(self):
        from normal_parts.cohort_second import next_group
        from normal_parts.multisurface import groups

        images = np.random.default_rng(42).integers(
            0, 255, (10, 32, 40, 3), dtype=np.uint8
        )
        rows, sub = next_group(images)
        bank, mask = groups(images)[1]
        np.testing.assert_array_equal(rows, bank)
        np.testing.assert_array_equal(sub, mask)
        self.assertIsNone(next_group(np.full_like(images, 128)))


class OutlineTests(unittest.TestCase):
    def test_both_evidence_and_size_required(self):
        from normal_parts.cohort_outline import eligible

        self.assertFalse(eligible([1, 1, 7], [2, 2, 4], 500, 10))
        self.assertFalse(eligible([3, 3, 6], [2, 2, 4], 500, 10))
        self.assertFalse(eligible([3, 3, 7], [2, 2, 4], 40, 10))
        self.assertTrue(eligible([3, 3, 7], [2, 2, 4], 41, 10))

    def test_color_continuation_and_unrelated_region(self):
        from normal_parts.cohort_outline import trace, unusual

        im = np.full((100, 100, 3), 120, "B")
        im[40:45, 20:75] = 220
        im[80:90, 20:90] = 230
        mask = np.zeros(im.shape[:2], bool)
        mask[30:60, 30:60] = True
        result = trace(unusual(im, mask), mask)
        self.assertTrue(result[42, 70])
        self.assertFalse(result[85, 40])
        self.assertFalse(trace(None, mask).any())
        self.assertFalse(trace(np.zeros_like(mask, dtype="f"), mask).any())

    def test_replay_requires_exact_proposals(self):
        from normal_parts.cohort_outline_results import replay as refine

        base = {"a": {"x": [10, 1, 2]}}
        data = {
            "a": {
                "comparison": [1, 1, 2],
                "limits": [2, 2, 4],
                "images": {"x": [10, [3, 3, 7], [4, 12]]},
            }
        }
        records = {"a": {"x": [[4, 12], [3, 5], [2, 5], [1, 2], [5, 6]]}}
        self.assertEqual(refine(base, data, records)["a"]["x"], [10, 5, 6])
        with self.assertRaises(ValueError):
            refine(base, data, {})
        records["a"]["x"][0] = [5, 12]
        with self.assertRaises(ValueError):
            refine(base, data, records)
