import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts.shared_witness_audit import audit, counts, original, regional, whiten


class AuditTests(unittest.TestCase):
    def test_cells_match_resized_mask(self):
        rng = np.random.default_rng(42)
        truth = rng.random((55, 76)) < 0.2
        hit, area = counts(truth, 9)
        mask = rng.random((9, 9)) < 0.3
        pred = cv.resize(
            mask.astype("uint8"), (76, 55), interpolation=cv.INTER_NEAREST
        ).astype(bool)
        self.assertEqual(area[mask].sum(), pred.sum())
        self.assertEqual(hit[mask].sum(), (pred & truth).sum())

    def test_silent_vs_misdirected(self):
        score = np.array([[[4, 1]], [[2, 6]], [[2, 1]]])
        truth = np.array([[[1, 0]]] * 3)
        proposal = score > 1
        mask = proposal & (score.max((1, 2), keepdims=True) > 5)
        np.testing.assert_array_equal(
            audit(score, proposal, mask, truth),
            [[1, 1, 0, 1, 1, 0], [0, 1, 1, 0, 0, 0], [1, 1, 0, 1, 1, 0]],
        )
        truth[2] = [[0, 1]]
        self.assertTrue(audit(score, proposal, mask, truth)[2, -1])

    def test_unusual_direction(self):
        x = torch.arange(-5.0, 6.0)[:, None, None].expand(-1, 2, 4)
        q = torch.tensor([[1.0, 1.0], [1.0, -1.0]])[:, :, None].expand(-1, -1, 4)
        score = whiten(x, q).square().sum(1)
        self.assertTrue((score[1] > score[0]).all())

    def test_independent_queries(self):
        v = torch.rand(18, 9, 9, generator=torch.Generator().manual_seed(7))
        q = v[:2].clone()
        q[1, 4, 4] = 10000
        for method in (original, regional):
            for batch, single in zip(method(v, q), method(v, q[:1])):
                torch.testing.assert_close(batch[:1], single)
            self.assertTrue(method(v, q)[2][1, 4, 4])

    def test_limit_photos_do_not_change_query_scores(self):
        v = torch.rand(40, 9, 9, generator=torch.Generator().manual_seed(7))
        q = v[:2].clone()
        before = regional(v, q, held_out=True)
        v[1::2] *= 100
        after = regional(v, q, held_out=True)
        torch.testing.assert_close(before[0], after[0])
        self.assertFalse(after[2].any())
        self.assertFalse(torch.equal(before[1], after[1]))
