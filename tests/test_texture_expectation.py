import unittest

import numpy as np
import torch

from normal_parts.texture_expectation import (
    Reference,
    distribution,
    features,
    fit,
    segment,
)
from normal_parts.texture_expectation_results import compare


class TestTextureExpectation(unittest.TestCase):
    def test_texture_is_not_a_predictor(self):
        image = np.full((48, 64, 3), 120, "B")
        grid = features(image)
        self.assertEqual(grid.shape, (12, 16, 6))
        self.assertEqual(grid[:, :, 5].max(), 0)
        model = fit(grid, 42, steps=2)
        changed = grid.copy()
        changed[:, :, 5] += 20
        mu, sd = distribution(model, torch.from_numpy(grid))
        mean, scale = distribution(model, torch.from_numpy(changed))
        torch.testing.assert_close(mu, mean)
        torch.testing.assert_close(sd, scale)
        self.assertTrue(torch.all(sd > 0))

    def test_normal_reference_and_added_detail(self):
        image = np.full((128, 128, 3), 120, "B")
        grid = features(image)
        image[48:80:2, 48:80] = 0
        changed = features(image)
        for net in (None, fit(grid, 7, steps=2)):
            model = Reference(net, [grid, grid])
            np.testing.assert_allclose(model.score(grid), 0, atol=1e-5)
            self.assertGreater(model.score(changed)[16, 16], 0)
            with self.assertRaises(ValueError):
                model.score(grid[:8])

    def test_determinism(self):
        grid = features(np.zeros((40, 60, 3), "B"))
        state = torch.get_rng_state()
        a, b = fit(grid, 7, steps=2), fit(grid, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))

    def test_pixel_grid(self):
        field = np.zeros((16, 16), "f")
        field[5, 7] = 9
        narrow, wide = segment(field, (63, 64))
        self.assertTrue(narrow[20, 28])
        self.assertTrue(np.all(~narrow | wide))
        self.assertGreater(wide.sum(), narrow.sum())

    def test_margin_and_previous_predictions(self):
        base = {"empty": (8, [[0, 0]]), "found": (8, [[4, 5]])}
        blank = {"images": {}, "limit": 1}
        fit_record = {
            "images": {k: [1.1, 8, [[3, 3], [5, 6]]] for k in base},
            "limit": 1,
        }
        record = {"raw": blank, "42": fit_record, "7": blank}
        rows = compare(base, record, 42)
        self.assertEqual(rows["empty"][1][2:5], [[5, 6], [0, 0], [0, 0]])
        self.assertEqual(rows["found"][1], [[4, 5]] * 6)
        fit_record["images"]["empty"][0] = 1.2
        self.assertEqual(compare(base, record, 42)["empty"][1][-2:], [[5, 6], [0, 0]])
        fit_record["images"]["empty"][0] = 1.6
        self.assertEqual(compare(base, record, 42)["empty"][1][-1], [5, 6])
        self.assertEqual(compare(base, record, 7)["empty"][1][-1], [0, 0])
        with self.assertRaises(ValueError):
            compare(base, {"raw": blank}, 42)
