import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts import site_free_space as free
from normal_parts.site_mobile_material import MobileInventory


class FreeSpaceTests(unittest.TestCase):
    def test_partial_targets_exclude_uncertain_band(self):
        support = np.zeros((15, 23), bool)
        support[4:10, 8:16] = True
        target = free.partial(support, 3)
        self.assertTrue((target[support] == 1).all())
        self.assertEqual(target[5, 5], -1)
        self.assertEqual(target[5, 4], 0)

    def test_available_area_excludes_occupied_pixels(self):
        logits = torch.ones((1, 2, 5, 7))
        logits[:, 0, 0] = -1
        logits[:, 1, :, :4] = -1
        model = free.FreeSpace(Mock(return_value=logits))
        area, space = model.predict(np.zeros((21, 31, 3), "B"))
        self.assertEqual(space.shape, (21, 31))
        self.assertFalse((space & ~area).any())
        self.assertTrue(space[15, 5])
        self.assertFalse(space[15, 30])
        self.assertFalse(space[0, 5])

    def test_free_space_cannot_introduce_a_new_alarm(self):
        compact, span, space = Mock(), Mock(), Mock()
        compact.boundary = np.eye(7, dtype=bool)
        blank = np.zeros_like(compact.boundary)
        compact.options.return_value = {"matched": blank}
        span.options.return_value = [blank] * 4
        model = MobileInventory(compact, span, space=space)
        self.assertFalse(model.predict(None).any())
        space.predict.assert_not_called()

    def test_fitting_repeats_and_preserves_rng(self):
        rng = np.random.default_rng(42)
        images = rng.integers(256, size=(8, 36, 44, 3), dtype="B")
        area = free.partial(images[0, :, :, 0] > 160, 1)
        masks = rng.random((8, 9, 11), dtype="f")
        state = torch.get_rng_state()
        models = [free.fit(images, area, masks, 7, steps=3) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        with torch.no_grad():
            x = free.inputs(images)
            self.assertTrue(torch.equal(models[0](x), models[1](x)))
