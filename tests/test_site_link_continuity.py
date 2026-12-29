import unittest

import numpy as np
import torch

from normal_parts import site_link_continuity as links


class LinkContinuityTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((80, 160), bool)
        self.mask[35:46] = True

    def test_profile_distinguishes_shifts_from_missing_material(self):
        self.mask[:, 80:] = np.roll(self.mask[:, 80:], 6, axis=0)
        self.mask[:, 20:30] = False
        width, step = links.profile(self.mask)
        self.assertEqual(step[80], 6)
        self.assertFalse(step[:60].any())
        self.assertFalse(width[20:30].any())
        self.assertEqual(width[80], 11)

    def test_synthetic_examples_are_repeatable_and_leave_source_unchanged(self):
        original = self.mask.copy()
        x, y = links.synthetic([self.mask], 42, 64)
        xx, yy = links.synthetic([self.mask], 42, 64)
        self.assertTrue(torch.equal(x, xx) and torch.equal(y, yy))
        self.assertTrue((y.sum(1) == 0).any())
        self.assertTrue((y.sum(1) > 0).any())
        np.testing.assert_array_equal(original, self.mask)

    def test_interpolation_ignores_isolated_scores(self):
        self.mask[:, 60:90] = False
        self.mask[:, 90:] = np.roll(self.mask[:, 90:], 20, axis=0)
        scores = np.zeros(160)
        scores[60:90] = 1
        scores[10:12] = 1
        region = links.outline(self.mask, scores, 0.5, 11)
        self.assertTrue(region[50, 75])
        self.assertFalse(region[40, 75])
        self.assertFalse(region[:, :55].any())
        self.assertFalse(links.outline(np.zeros_like(self.mask), scores, 0.5, 11).any())

    def test_vertical_pair_reconstruction_and_calibration(self):
        image = np.zeros((*self.mask.shape, 3), "B")
        image[self.mask] = [0, 0, 255]
        broken = image.copy()
        broken[:, 60:90] = 0
        test = np.stack([image, broken]).transpose(0, 2, 1, 3)
        row = np.array(
            [[0, 0, 10, 80, 800, 5, 40], [150, 0, 10, 80, 800, 155, 40]], float
        )
        parts = [test[:1], test[:1], test]
        rows = [np.repeat(row[None], len(batch), axis=0) for batch in parts]
        keep = np.arange(512) == 7
        rng = torch.random.get_rng_state()
        changes = links.review(parts, rows, 1, keep, 160)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(set(changes), {(1, 2), (1, 3)})
        for mask in changes.values():
            self.assertEqual(mask.shape, (160, 80))
            self.assertTrue(mask[75, 40])
            self.assertFalse(mask[30, 40])
        self.assertEqual(links.review(parts, rows, 1, ~np.ones(512, bool), 160), {})

    def test_existing_warning_takes_precedence_for_each_seed(self):
        from pathlib import Path

        from normal_parts.site_set_completion_check import supplement_links

        prior = np.array([[[12, 0, 0], [0, 0, 0]]])
        path = Path("test/good/000.png")
        result = supplement_links(
            Path("."), [path], prior, {(0, 2): self.mask, (0, 3): self.mask}
        )
        np.testing.assert_array_equal(result[0, :, 0], [12, self.mask.sum()])
        self.assertEqual(prior[0, 1, 0], 0)
