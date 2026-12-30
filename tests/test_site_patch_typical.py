import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_patch_typical as typ


class TypicalPatchTests(unittest.TestCase):
    def test_distance_distinguishes_values_inside_reference_range(self):
        images = np.full((2, 12, 12, 3), 60, np.uint8)
        images[1] = 100
        query = np.full_like(images, 80)
        query[1] = 90
        w = typ.pr.bank(42)
        limits = typ.pr.bounds(images, w)
        raw = typ.pr.extract(query, w, limits)
        self.assertEqual(raw[:, 0].max(), 0)
        features = typ.distances(images, query)
        self.assertEqual(features[0].max(), 0)
        self.assertEqual(features[1, 0].mean(), 0.5)

    def test_uniform_reference_does_not_depend_on_other_queries(self):
        train = np.full((17, 12, 12, 3), 60, np.uint8)
        query = train.copy()
        query[0] = 63
        query[-1] = 255
        batch = typ.distances(train, query)
        self.assertTrue(torch.isfinite(batch).all())
        self.assertEqual(batch[0, 0].mean(), 1)
        torch.testing.assert_close(batch[:1], typ.distances(train, query[:1]))

    def test_same_width_control_and_crossed_outlines(self):
        x = torch.zeros(3, 24, 15, 15)
        x[:, 12:] = 1
        a = np.full((3, 15, 15), -1, dtype="f")
        b = a.copy()
        b[2, 4:10, 4:10] = 2
        y = torch.zeros(3, 15, 15)
        with patch.object(typ.pr, "neural", side_effect=[a, b]) as fit:
            masks = typ.compare([(x, y)], x, 2, 42)
        first, second = fit.call_args_list
        for inputs in [first.args[0][0][0], first.args[1]]:
            self.assertEqual(inputs.shape, x.shape)
            self.assertEqual(inputs[:, 12:].sum(), 0)
        self.assertEqual(second.args[1][:, 12:].min(), 1)
        self.assertEqual(first.args[2], second.args[2])
        self.assertEqual(masks.shape, (1, 6, 15, 15))
        self.assertFalse(masks[:, [0, 3]].any())
        self.assertTrue(masks[0, 1, 6, 6])
        np.testing.assert_array_equal(masks[:, 2], masks[:, 4])
        np.testing.assert_array_equal(masks[:, 1], masks[:, 5])

    def test_incompatible_modes(self):
        with self.assertRaisesRegex(ValueError, "unfiltered"):
            typ.pr.run([], typical=True, visible=True)

    def test_paired_audit_accounts_for_source_rotation(self):
        clean = torch.arange(48).reshape(48, 1, 1, 1).expand(48, 1, 128, 128)
        inputs = torch.cat([clean, clean, clean.roll(1, 0), clean.roll(2, 0)])
        masks = np.ones((144, 128, 128), bool)
        inputs[49::3] += 100
        np.testing.assert_array_equal(typ.unchanged(inputs, masks), [1, 0, 1])
