import unittest

import numpy as np
import torch

from normal_parts.exemplar import (
    calibrate,
    nearest,
    predict,
    reference,
    rescore,
    select,
)
from normal_parts.exemplar_results import replay


class ExemplarTest(unittest.TestCase):
    def test_exact_neighbor(self):
        rows = torch.tensor([[0.0, 0.0], [3.0, 4.0], [5.0, 7.0]])
        x = torch.tensor([[2.0, 2.0], [0.0, 0.0], [8.0, 9.0]])
        actual = nearest(x, (rows.T, (rows**2).sum(1)))
        np.testing.assert_allclose(actual, torch.cdist(x, rows).amin(1).numpy())

    def test_match_and_peer_agreement(self):
        net = [
            (torch.nn.Sequential(torch.nn.Identity()), torch.zeros(30), torch.ones(30))
        ]
        ref = reference(net, np.zeros((24, 30), "f"))
        a = np.ones((4, 4, 30), "f")
        mask = np.zeros((4, 4), bool)
        mask[:2] = True
        peer = mask.copy()
        peer[1] = False
        dist = rescore(net, ref, a, None, [(None, mask)], [(None, peer)])
        self.assertEqual(dist[0][4], 0.5)
        np.testing.assert_allclose(dist[0][:4], np.sqrt(30), atol=0.00001)
        self.assertEqual(rescore(net, ref, a, None, [], []), [])

    def test_selection(self):
        cut = calibrate([[[1, 2, 3, 4, 1]], []])
        self.assertEqual(select([[2, 4, 3, 4, 0.1], [1, 3, 1, 3, 0.5]], cut), 1)
        self.assertIsNone(select([[1, 2, 1, 2, 1]], cut))
        self.assertIsNone(select([], cut))
        with self.assertRaises(ValueError):
            calibrate([[]])
        prior = np.ones((5, 5), bool)
        self.assertIs(predict(None, None, None, None, None, prior), prior)

    def test_replay_does_not_use_hits(self):
        rows = {"n": {"k": [5, 0, 0]}}
        prior = {
            "n": {
                "cal": [[[1] * 5]],
                "images": {"k": [5, [[[1] * 5, 0, 3], [[1] * 5, 4, 5]]]},
            }
        }
        data = {
            "n": {
                "cal": [[[1] * 5]],
                "images": {"k": [[2, 3, 2, 3, 0.5], [1, 2, 1, 2, 0.5]]},
            }
        }
        self.assertEqual(replay(rows, prior, data)["n"]["k"], [5, 0, 3])
        self.assertEqual(rows["n"]["k"], [5, 0, 0])
        data["n"]["images"]["k"].pop()
        with self.assertRaises(ValueError):
            replay(rows, prior, data)

    def test_new_counts_replace_stale_masks(self):
        rows = {"n": {"k": [5, 0, 0]}}
        prior = {"n": {"cal": [[[1] * 5]], "images": {"k": [5, [[[1] * 5, 0, 3]]]}}}
        data = {
            "n": {
                "cal": [[[1] * 5]],
                "images": {"k": [[2, 3, 2, 3, 0.5]]},
                "recount": {"k": [[4, 5]]},
            }
        }
        self.assertEqual(replay(rows, prior, data)["n"]["k"], [5, 4, 5])
        self.assertEqual(prior["n"]["images"]["k"][1][0][1:], [0, 3])
        data["n"]["recount"]["k"][0][0] = 6
        with self.assertRaises(ValueError):
            replay(rows, prior, data)

    def test_both_scans_and_distance_summaries(self):
        from normal_parts.exemplar import joint

        cuts = [np.ones(4)] * 2
        groups = [[[1, 1.42, 1, 1.42, 0.6]], [[1, 1, 1, 1.5, 0.6], [1, 1, 1, 9, 0.49]]]
        self.assertEqual(joint(groups, cuts), (1, 0))
        self.assertEqual(joint(groups, cuts, features=(1,)), (0, 0))
        self.assertIsNone(joint(groups, cuts, margin=1.5))
        self.assertIsNone(joint([[], []], cuts))

    def test_only_one_new_hit_per_run(self):
        from normal_parts.exemplar_results import before, current
        from normal_parts.five_product_audit import audit

        for seed in ("42", "7"):
            rows = before(seed)
            revised = current(seed)
            changes = [
                (v, revised[n][k])
                for n, d in rows.items()
                for k, v in d.items()
                if v != revised[n][k]
            ]
            self.assertEqual(len(changes), 1)
            old, new = changes[0]
            self.assertEqual(old[2], 0)
            self.assertGreater(new[1], 0)
            self.assertTrue(all(v[-1] for n, g, v in audit(revised)))
