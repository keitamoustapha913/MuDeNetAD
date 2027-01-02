import unittest

import numpy as np
import torch

from normal_parts.shared_site_fragment import (
    fragment,
    rotate,
    simulate,
    template,
    train,
    vote,
)


class FragmentTest(unittest.TestCase):
    def setUp(self):
        self.bank = torch.zeros(12, 3, 32, 32)
        self.bank[:, :, 12:20, 6:26] = 1
        self.bank[:, 2, 15:17, 26:31] = 1
        self.bank[:4, 2, 2:4, 2:30] = 0.7

    def test_fragment_rejects_specks_and_intact_components(self):
        image = np.zeros((80, 80, 3), "B")
        image[4:24, 4:24, 2] = 255
        self.assertIsNone(fragment(image, 90, 2, 100, 32))
        image[32:36, 32:36, 2] = 255
        self.assertIsNone(fragment(image, 90, 2, 100, 32))
        image[32:46, 32:46, 2] = 255
        obs, center = fragment(image, 90, 2, 100, 32)
        np.testing.assert_allclose(center, [38.5, 38.5])
        self.assertEqual(obs.shape, (1, 3, 16, 16))
        image[32:52, 32:52, 2] = 255
        self.assertIsNone(fragment(image, 90, 2, 100, 32))

    def test_preserving_context_leaves_fragment_and_direction_unchanged(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x, a, y = simulate(self.bank)
            torch.manual_seed(7)
            z, b, v = simulate(self.bank, True)
        torch.testing.assert_close(x[:, :2], z[:, :2])
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(y, v)
        torch.testing.assert_close(a.norm(dim=1), torch.ones(len(a)))
        self.assertGreater(z[:, 2].sum(), x[:, 2].sum())

    def test_missing_region_is_on_cut_side(self):
        self.bank[:, 2, :5] = 0
        part, missing, center = template(self.bank, np.ones((10, 8)), True)
        self.assertFalse((missing & (part > 0)).any())
        self.assertEqual(part.sum(), 80)
        self.assertTrue(missing[16, 30])
        np.testing.assert_allclose(center, [10.5, 15.5])

    def test_rotation_translates_expected_center_and_direction(self):
        a = np.zeros((9, 9), "f")
        a[4, 6] = 1
        b = rotate(a, np.array([4.0, 4.0]), 90, np.array([10.0, 10.0]), (16, 16))
        self.assertEqual(b[12, 10], 1)

    def test_repeated_training_matches(self):
        a = train(self.bank, 7, steps=2, preserve=True)
        b = train(self.bank, 7, steps=2, preserve=True)
        with torch.no_grad():
            np.testing.assert_array_equal(
                vote(a, self.bank[:1]), vote(b, self.bank[:1])
            )
