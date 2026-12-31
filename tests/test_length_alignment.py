import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import length_alignment as la
from normal_parts.length_alignment_results import compare


class LengthAlignmentTests(unittest.TestCase):
    def test_alignment_reverses_direction(self):
        image = np.zeros((100, 160), "B")
        image[47:54, 35:95] = 170
        image[41:60, 35:45] = 240
        reference = la.crop(image, np.array([[35, 50]]), np.array([[1, 0]]), 60)
        rows = np.array([[60, 10, 65, 50, np.pi, 1]])
        score, start, axis, _ = la.align(
            image, rows, np.array([60, 90]), reference.astype("f")
        )
        self.assertAlmostEqual(score[0], 1)
        np.testing.assert_allclose(start, [35, 50], atol=1e-5)
        np.testing.assert_allclose(axis, [1, 0], atol=1e-5)

    def test_only_disputed_segment(self):
        poses = [(None, np.array([20, 20]), np.array([0, 1]), None)] * 2
        mask = la.render(poses, [30, 45], [0, 1], [1, 1], 6, (80, 80))
        self.assertTrue(mask[50:66, 17:24].all())
        self.assertEqual(mask.sum(), 16 * 7)

    def test_same_object_cannot_vote_twice(self):
        items = [(0, [0]), (0, [1])]
        pose = (np.ones(2), np.zeros(2), np.array([1, 0]), None)
        models = {"42": (lambda x: torch.tensor([[0, 1], [0, 1]]), 2, None)}
        with (
            patch.object(la, "groups", return_value=items),
            patch.object(la, "align", return_value=pose),
        ):
            result = la.measure(
                np.zeros((32, 32, 3), "B"),
                np.zeros((2, 6)),
                np.array([10, 15]),
                None,
                models,
                4,
            )
        self.assertEqual(result, {})

    def test_classifier_learns_extent(self):
        bank = np.zeros((2, 3, 17, 60), "B")
        bank[:, :, 6:11, 4:32] = 200
        bank[1, :, 6:11, 32:48] = 200
        with torch.random.fork_rng(devices=[]):
            original = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, original)
            torch.set_num_threads(1)
            state = torch.get_rng_state()
            net = la.fit(bank, 42)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            x = torch.tensor(bank[:, 0], dtype=torch.float32)[:, None] / 128 - 1
            self.assertEqual(net(x).argmax(1).tolist(), [0, 1])

    def setUp(self):
        self.base = {"a": (10, [[0, 0]]), "b": (10, [[2, 4]]), "c": (10, [[5, 6]])}
        self.record = {
            "sizes": [10, 20],
            "width": 3,
            "inventory": [0, 1],
            "42": {
                "images": {k: [[0.5, 0.3, 0.8], 10, 8, 9] for k in self.base},
                "limits": [0.5] * 3,
            },
        }

    def test_strict_cutoffs_and_replacement(self):
        rows = compare(self.base, self.record, 42)
        self.assertEqual(rows["a"][1], [[0, 0]] * 3 + [[8, 9]] * 2)
        self.assertEqual(rows["b"][1], [[2, 4]] * 4 + [[8, 9]])
        self.assertEqual(rows["c"][1], [[5, 6]] * 5)
        self.assertEqual(compare(self.base, None, 42)["b"][1], [[2, 4]] * 5)

    def test_invalid_archive(self):
        for row in [
            ([0, 0, float("nan")], 10, 8, 9),
            ([0, 0, 1], 11, 8, 9),
            ([0, 0, 1], 10, 10, 9),
            ([0, 0, 0], 10, 8, 9),
        ]:
            self.record["42"]["images"]["a"] = row
            with self.assertRaises(ValueError):
                compare(self.base, self.record, 42)
