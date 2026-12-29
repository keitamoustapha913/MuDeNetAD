import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_profile_views as views


class ProfileViewTest(unittest.TestCase):
    def test_reflection_uses_pixel_centers_and_preserves_input(self):
        points = np.array([[0.0, 2.0], [8.0, 0.0]])
        for code, expected in zip(
            views.FLIPS,
            [points, [[8, 2], [0, 0]], [[0, 0], [8, 2]], [[8, 0], [0, 2]]],
            strict=True,
        ):
            result = views.restore(points, (3, 9), code)
            np.testing.assert_array_equal(result, expected)
            np.testing.assert_array_equal(views.restore(result, (3, 9), code), points)
        np.testing.assert_array_equal(points, [[0, 2], [8, 0]])

    def test_swapped_centers_recover_original_order(self):
        image = np.zeros((140, 180, 3), "B")
        y, x = np.mgrid[:49, :106]
        grid = np.stack([np.stack([x, y + i], 2) for i in [0, 50, 80]]).astype("f")
        records = []
        for code in views.FLIPS:
            ids = [0, 1, 2] if code is None else [1, 0, 2]
            records.append(
                (
                    np.array([3, 2, 1]),
                    np.array([40, 65, 20])[ids],
                    views.restore(grid[ids], image.shape, code),
                )
            )
        data = views.describe(image, records)
        np.testing.assert_array_equal(data[3], np.tile([40, 65], (4, 1)))
        self.assertTrue(np.all(data[0][:, :, 5:] == 0))
        pairs = np.array([[[0, 74], [65, 74]], [[0, 24], [40, 24]]])
        self.assertFalse(views.targets(data[2], data[1], pairs).any())
        self.assertFalse(views.targets(data[2], data[1], pairs[:, ::-1]).any())
        model = (torch.nn.Linear(11, 1), torch.zeros(11), torch.ones(11))
        for _, ends, coords in views.select(data, records, model):
            np.testing.assert_array_equal(ends, [40, 65, 20])
            np.testing.assert_array_equal(coords, grid)

    def test_votes_and_compact_precedence(self):
        blank = np.zeros((4, 4), bool)
        full = ~blank
        result = (np.zeros((4, 1)),)
        comparisons = [([None, full], n) for n in (2, 3, 4, 0)]
        with patch(
            "normal_parts.site_template_completion.masks",
            return_value=[(blank, full)] * 3 + [(full, full)],
        ):
            rows = list(views.combined(result, 0, comparisons, blank.shape))
        self.assertEqual(
            [[m.any() for m in r] for r in rows],
            [[True, False, False] * 2, [True, True, False] * 2, [True] * 6, [True] * 6],
        )

    def test_seeded_ranker(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(8, 4, 2, 11))
        errors = abs(x[..., 0])
        a, b = [views.learn(x, errors, 7, steps=3)[0] for _ in range(2)]
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p, q)
