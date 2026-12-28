import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_remnant as rem


class TestReview(unittest.TestCase):
    def setUp(self):
        self.base = np.zeros((32, 32), bool)
        self.base[0, 0] = True
        self.region = np.ones_like(self.base)
        self.inv = SimpleNamespace(
            pop=SimpleNamespace(count=2, radius=2, cutoff=4),
            bank=np.array([[[0.0], [1.0]]]),
            region=self.region,
        )
        self.review = rem.Review((None, None), (0.1,) * 3)

    def test_partial_views_keep_center(self):
        x = torch.ones(20, 1, 24, 24)
        out = rem.occlude(x, torch.zeros_like(x))
        self.assertTrue(out[:, :, 11:13, 11:13].all())
        self.assertTrue((out.flatten(1).sum(1) < 576).all())

    def test_non_inventory_warning_untouched(self):
        for result in self.review.options(None, self.inv, self.base, self.base):
            self.assertIs(result, self.base)

    def evaluate(self, second=3, identity=1.0, peak=5):
        rows = np.array([[[8, 5, 5], [peak, 10, 10], [3, 23, 23]]])
        z = np.array([[[0.0], [0.0], [identity]]])
        with (
            patch.object(rem, "search", return_value=(rows, None)),
            patch.object(
                rem,
                "responses",
                side_effect=[(np.array([[4, -3, s]]), z) for s in (3, second)],
            ),
        ):
            return self.review.options(None, self.inv, self.base, self.region)

    def test_recovers_lower_ranked_candidate(self):
        *controls, local, deficit = self.evaluate()
        self.assertIs(deficit, self.region)
        for mask in controls:
            self.assertIs(mask, self.base)
        self.assertTrue(local[23, 23] and local[0, 0])
        self.assertFalse(local[10, 10] or self.base[23, 23])

    def test_disagreement_preserves_warning(self):
        first, second, joint, local, deficit = self.evaluate(second=0.5)
        self.assertIs(first, self.base)
        for mask in (second, joint, local, deficit):
            self.assertIs(mask, self.region)

    def test_wrong_inventory_preserves_warning(self):
        for mask in self.evaluate(identity=0.0):
            self.assertIs(mask, self.region)

    def test_deficit_allows_replacement(self):
        *_, local, deficit = self.evaluate(peak=3.5)
        self.assertIs(deficit, local)
        self.assertFalse(deficit[10, 10])


class TestColorReview(unittest.TestCase):
    def test_lookup_and_validation(self):
        from normal_parts.site_chromatic_review import ColorReview, index

        dark = np.zeros((12, 12, 3), np.uint8)
        red = dark.copy()
        red[:, :, 2] = 255
        blue = dark.copy()
        blue[:, :, 0] = 255
        self.assertEqual(index(red)[0, 0], 63)
        self.assertEqual(index(blue)[0, 0], 63 * 64 * 64)
        table = np.zeros(64**3, "f")
        table[63] = 1
        table[63 * 64 * 64] = 2
        with patch("normal_parts.site_chromatic_review.colorfit", return_value=table):
            model = ColorReview.learn([dark], [dark, red], 42)
        self.assertEqual(model.limit, 1)
        self.assertFalse(model.mask(red).any())
        self.assertTrue(model.mask(blue).all())

    def test_seeded_fit_preserves_rng(self):
        from normal_parts.site_chromatic_review import colorfit

        a = np.full((24, 24, 3), 120, np.uint8)
        state = torch.get_rng_state()
        prior = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            first = colorfit([a], 7)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            np.testing.assert_array_equal(first, colorfit([a], 7))
            self.assertTrue(np.isfinite(first).all())
            self.assertGreater(first[63], first[30 * 4161])
        finally:
            torch.set_num_threads(prior)
