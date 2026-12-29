import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_stable_cells as cells
from normal_parts import site_stable_cells_check as audit


def sparse():
    rng = np.random.default_rng(42)
    a = np.zeros((512, 24, 30), "f")
    for y in range(0, 24, 12):
        for x in range(0, 30, 10):
            a[
                np.arange(512),
                y + rng.integers(12, size=512),
                x + rng.integers(10, size=512),
            ] = 1
    return a


class TestCells(unittest.TestCase):
    def test_discovers_different_layout_and_rotation(self):
        a = sparse()
        for data in (a, np.rot90(a, axes=(1, 2))):
            found = cells.discover(data)
            self.assertEqual(len(found), 6)
            np.testing.assert_array_equal(cells.totals(data, found), np.ones((512, 6)))
            self.assertEqual(len(list(cells.interfaces(found))), 7)

    def test_declines_empty_or_unstructured_photos(self):
        self.assertIsNone(cells.discover(np.zeros((32, 24, 30))))
        self.assertIsNone(cells.discover(np.ones((32, 24, 30))))

    def test_edges_in_both_orientations(self):
        grid = cells.discover(sparse())
        images = np.full((2, 24, 30, 3), 100, dtype="B")
        images[0, :12, 8:12] = 0
        images[1, 10:14, 10:20] = 0
        expected = np.zeros(images.shape[:3], bool)
        expected[0, :12, 9:11] = True
        expected[1, 11:13, 10:20] = True
        np.testing.assert_array_equal(cells.missing_edges(images, grid, 50), expected)

    def test_higher_missing_logit_wins_over_surplus(self):
        grid = cells.discover(sparse())
        model = cells.StableCells(
            np.zeros((24, 30)), grid, None, np.zeros(2), np.ones(6)
        )
        images = np.zeros((1, 24, 30, 3), dtype="B")
        score = np.full((1, 6, 2), -1.0)
        score[0, 0] = [6.0, 0.4]
        with patch.object(cells, "logits", return_value=score):
            mask = model.predict(images)
        self.assertTrue(mask[0, :12, :10].all())
        self.assertEqual(mask.sum(), 120)

    def test_seeded_learning_preserves_rng(self):
        a = sparse()[:12]
        grid = cells.discover(sparse())
        x = cells.batch(a, grid)
        state = torch.get_rng_state()
        net = cells.fit(x, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(cells.logits(net, x, len(a)).shape, (12, 6, 2))

    def test_boundary_classifier_distinguishes_a_missing_strip(self):
        grid = cells.discover(sparse())
        x = np.zeros((4, 24, 30, 3), dtype="B")
        x[:, :, 9:11] = 220
        x[:, :, 19:21] = 220
        x[:, 11:13] = 220
        net = cells.fit_edges(x, grid, 7, steps=100)
        changed = x.copy()
        changed[0, :11, 9:11] = 0
        result = cells.learned_edges(net, grid, x, changed)
        self.assertTrue(result[0, :12, 9:11].all())
        self.assertEqual(result.sum(), 24)

    def test_existing_paths_are_preserved(self):
        result = audit.extend(None, {s: {"symmetric": s} for s in (42, 7)})
        for s in result:
            self.assertEqual(result[s], dict.fromkeys(audit.METHODS, s))
