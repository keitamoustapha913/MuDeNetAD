import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.site_cast import Cast, extend, pixels, unusual
from normal_parts.site_cast_probe import simulate


class CastTests(unittest.TestCase):
    def setUp(self):
        self.mark = np.zeros((12, 12), bool)
        self.mark[:3, :3] = True
        self.idx = np.nonzero(np.ones_like(self.mark))
        self.bank = [(np.array([0]), (np.array([[2.0, 0.0]]), np.array([[0.0, 2.0]])))]

    def test_require_healthy_coverage_and_compare_direction(self):
        shift = np.array([2.0, 0.0])
        self.assertFalse(unusual(self.mark, shift, [], 0))
        self.assertFalse(unusual(self.mark, shift, self.bank, 0))
        self.assertTrue(unusual(self.mark, shift, self.bank, 1))
        self.assertFalse(unusual(~self.mark, shift, self.bank, 1))

    def test_transfer_separated_change_and_ignore_reverse_shift(self):
        errors = np.zeros((*self.mark.shape, 2))
        errors[self.mark] = [4, 0]
        errors[7:11, 7:11] = [3, 0]
        errors[7:11, :4] = [-4, 0]
        errors[5, 5] = [4, 0]
        result = extend(self.mark, self.idx, errors[self.idx], 1, 3, self.bank, 0)
        self.assertTrue(result[8, 8])
        self.assertFalse(result[8, 2])
        self.assertFalse(result[5, 5])
        self.assertTrue(result[self.mark].all())
        np.testing.assert_array_equal(
            extend(self.mark, self.idx, errors[self.idx], 4, 3, self.bank, 0), self.mark
        )

    def test_fit_keep_existing_masks_and_select_lower_validation_error(self):
        image = np.full((12, 12, 3), 140, "B")
        glint = SimpleNamespace(region=np.ones_like(self.mark), cut=100, scale=8)
        self.assertIsNone(Cast.learn(glint, [image * 0], [image], 7))
        state = torch.get_rng_state()
        model = Cast.learn(glint, [image], [image], 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(model.error.argmin(), 0)
        for mask in model.options(None, self.mark, self.mark):
            np.testing.assert_array_equal(mask, self.mark)
        empty = np.zeros_like(self.mark)
        for mask in model.options(None, empty, empty):
            self.assertFalse(mask.any())
        for mask in model.options(image, empty, self.mark):
            np.testing.assert_array_equal(mask, self.mark)

    def test_probe_preserves_brightness_and_original(self):
        im = np.full((80, 80, 3), 150, "B")
        model = SimpleNamespace(region=np.ones(im.shape[:2], bool), cut=100, width=4)
        mark, truth, changed = simulate(im, model, np.random.default_rng(17))
        self.assertTrue((truth & ~mark).any())
        self.assertTrue((im == 150).all())
        np.testing.assert_array_equal(im.sum(2), changed.sum(2))
        np.testing.assert_array_equal(truth, (im != changed).any(2))
        a, b, idx = pixels(changed, model.region, model.cut)
        self.assertEqual(len(a), len(idx[0]))
        self.assertTrue((b != 0).any())
