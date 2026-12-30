import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_misplaced_texture as transfer


class MisplacedTextureTests(unittest.TestCase):
    def test_keep_local_warnings_and_whole_exchanges(self):
        y, x = np.indices((7, 13))
        source = x < 6
        target = x > 7
        regions = [source & (y < 3), source & (y >= 3), target]
        self.assertFalse(
            transfer.eligible(source | target, [source, target], source, target)
        )
        for prior in (regions[0], regions[1] | target, np.zeros_like(source)):
            self.assertTrue(transfer.eligible(prior, regions, source, target))
        for prior in (
            target,
            source | target,
            source,
            source & (x == 1),
            np.ones((2, 2), bool),
        ):
            self.assertFalse(transfer.eligible(prior, regions, source, target))

    def test_prioritize_texture_outside_detected_items(self):
        image = np.zeros((80, 80, 3), "B")
        cell = np.ones((40, 40), bool)
        mask = np.zeros((80, 80), bool)
        mask[35:45, 35:45] = True
        with patch.object(
            transfer.interior, "centers", return_value=[(20, 20, 1), (32, 30, 1)]
        ):
            self.assertFalse(transfer.between_items(image, mask, cell, (2, 6)))
            self.assertTrue(
                transfer.between_items(image, np.roll(mask, 25, axis=1), cell, (2, 6))
            )
        with patch.object(transfer.interior, "centers", return_value=None):
            self.assertFalse(transfer.between_items(image, mask, cell, (2, 6)))

    def test_outline_keeps_only_connected_patch_in_destination(self):
        field = np.zeros((90, 90), "f")
        field[5:38, 5:38] = 1
        field[55:71, 10:26] = 1
        field[:, 50:] = 1
        cell = np.indices(field.shape)[1] < 42
        mask = transfer.outline(field, cell)
        self.assertTrue(mask[20, 20])
        self.assertFalse(mask[61, 17])
        self.assertFalse(mask[:, 50:].any())
        self.assertIsNone(transfer.outline(field * 0, cell))

    def test_peaks_use_a_different_origin(self):
        left = np.indices((20, 40))[1] < 20
        cells = np.stack([left, ~left])
        p = cells.transpose(1, 2, 0).astype("f")
        self.assertTrue((transfer.peaks(p, cells) == 0).all())
        p[:, :20] = [0, 1]
        np.testing.assert_allclose(transfer.peaks(p, cells), [[1, 1], [0, 0]])

    def test_normal_texture_training_and_odd_sizes(self):
        images = np.full((3, 129, 161, 3), 100, "B")
        images[:, :, 82::2] = 220
        cell = np.indices((17, 21))[1] < 10
        state = torch.get_rng_state()
        model = transfer.fit(images, np.stack([cell, ~cell]), 42, steps=80)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        p = transfer.predict(model, transfer.texture(images[0]))
        self.assertEqual(p.shape, (65, 81, 2))
        self.assertGreater(p[30, 12, 0], 0.9)
        self.assertGreater(p[30, 62, 1], 0.9)
