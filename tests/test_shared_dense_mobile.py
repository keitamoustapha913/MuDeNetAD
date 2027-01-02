import unittest

import torch

from normal_parts.shared_dense_mobile import (
    classify,
    distances,
    edits,
    features,
    train_editor,
    verify,
)


class MobileInventoryTest(unittest.TestCase):
    def setUp(self):
        self.types = torch.eye(2)[[0, 1, 0, 0]].repeat(3, 1, 1)
        self.scores = torch.tensor(
            [[8.0, 1.0], [7.0, 1.0], [-5.0, 4.0], [-6.0, 6.0]]
        ).repeat(3, 1, 1)

    def test_synthetic_changes_preserve_rank_and_change_inventory(self):
        rows, labels = edits(self.scores, self.types)
        self.assertEqual(labels.bincount().tolist(), [3, 6, 6, 6])
        self.assertEqual(rows[3, :, 0].tolist(), [7, -5, -6])
        self.assertEqual(rows[6, :, 0].tolist(), [8, 8, 7])
        self.assertTrue(torch.equal(rows[9, :, :2], rows[0, :, :2]))
        self.assertEqual(features(rows)[9, -2:].tolist(), [0, 2])
        self.assertEqual(features(rows)[0, -2:].tolist(), [1, 1])

    def test_other_photos_only_and_no_test_neighbors(self):
        x = torch.tensor(
            [
                [0.0, 1.0, 2.0, 3.0],
                [10.0, 11.0, 12.0, 13.0],
                [1.0, 4.0, 5.0, 6.0],
                [4.0, 5.0, 6.0, 7.0],
            ]
        )
        d = distances(x.unsqueeze(-1), 2)
        self.assertEqual(d[:, 0].tolist(), [10, 9, 0, 3])
        self.assertEqual(d[0, 3].item(), 7)

    def test_edits_can_be_learned_without_healthy_warnings(self):
        model = train_editor(self.scores, self.types, 42)
        rows, y = edits(self.scores, self.types)
        result = classify(model, rows[:, :, :2], rows[:, :, 2:], 3)
        self.assertTrue(torch.equal(result, y))

    def test_validation_controls_distance_and_training_controls_identity(self):
        s = self.scores.repeat(3, 1, 1)
        t = self.types.repeat(3, 1, 1)
        s[2, 1, 1] = 3
        s[3, 1, 1] = 3
        s[4, 1, 1] = 5
        s[6, 2, 1] = 2
        t[7, 0] = 0.5
        pred = torch.tensor([0, 0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(verify(pred, s, t, 2, 3).tolist(), [0, 0, 0, 0, 1, 0, 2, 0, 3])
        self.assertEqual(pred[3].item(), 1)
