import unittest

import numpy as np
import torch

from normal_parts.shared_site_edits import (
    crops,
    edits,
    infer,
    localize,
    partial_loss,
    regions,
    train_net,
)


class SiteEditsTest(unittest.TestCase):
    def test_partial_targets_restore_the_source(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            bank = torch.zeros(1, 32, 32)
            bank[:, 4:24, 10:22] = 1
            x, kind, truth = edits(bank, 100)
        self.assertEqual(set(kind.tolist()), set(range(4)))
        partial = kind == 3
        self.assertTrue((truth[partial].sum((1, 2)) > 0).all())
        self.assertTrue((x[partial].sum((1, 2, 3)) > 0).all())
        torch.testing.assert_close(
            x[partial, 0] + truth[partial], bank.expand(partial.sum().item(), -1, -1)
        )
        self.assertFalse(x[kind == 1].any())
        self.assertTrue(truth[kind == 1].all())
        self.assertFalse(truth[kind == 0].any())
        torch.testing.assert_close(x[kind == 2, 0], truth[kind == 2])

    def test_crops_exclude_neighbors(self):
        ids = np.array([[0, 1], [0, 0]])
        batch = crops(ids == 1, regions(ids))
        self.assertFalse(batch[0].any())
        self.assertTrue(batch[1].all())

    def test_calibration_and_site_boundaries(self):
        ids = np.array([[0, 1, 1], [0, 0, 2]])
        material = ids == 2
        scores = np.array([[3, 0, 0], [0, 0, 4], [0, 5, 0]])
        masks = np.ones((3, 32, 32), "f")
        boxes = regions(ids)
        whole, damage = localize(material, boxes, scores, masks, [3, 0, 0])
        np.testing.assert_array_equal(whole, ids == 2)
        np.testing.assert_array_equal(damage, ids == 1)
        whole, damage = localize(material, boxes, scores, masks, [0, 5, 4])
        np.testing.assert_array_equal(whole, ids == 0)
        self.assertFalse(damage.any())

    def test_training_repeat(self):
        bank = np.zeros((4, 32, 32), "f")
        bank[:, 5:16, 6:20] = 1
        a = infer(train_net(bank, 7, steps=2), bank)
        b = infer(train_net(bank, 7, steps=2), bank)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
            self.assertTrue(np.isfinite(x).all())

    def test_smoothing_changes_only_cut_edges(self):
        bank = torch.ones(2, 32, 32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8)
            x, kind, truth = edits(bank, 48)
            torch.manual_seed(8)
            soft, labels, target = edits(bank, 48, True)
        torch.testing.assert_close(kind, labels)
        torch.testing.assert_close(x[kind != 3], soft[kind != 3])
        self.assertTrue(((target > 0) & (target < 1)).any())
        torch.testing.assert_close((target > 0.5).float(), truth)
        torch.testing.assert_close(
            soft[kind == 3, 0] + target[kind == 3], torch.ones_like(target[kind == 3])
        )

    def test_only_partial_edits_supervise_localization(self):
        logits = torch.zeros(4, 4, 4, requires_grad=True)
        truth = torch.ones_like(logits)
        loss = partial_loss(logits, truth, torch.arange(4))
        loss.backward()
        self.assertFalse(logits.grad[:3].any())
        self.assertTrue((logits.grad[3] < 0).all())
        self.assertEqual(partial_loss(logits, truth, torch.zeros(4)).item(), 0)
