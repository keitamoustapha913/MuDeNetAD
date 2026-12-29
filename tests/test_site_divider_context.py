import unittest

import numpy as np
import torch

from normal_parts import site_divider_context as div
from normal_parts.site_stable_cells import mark_edges


class DividerTests(unittest.TestCase):
    def setUp(self):
        halves = [slice(0, 48), slice(48, 96)]
        self.cells = [(a, b) for a in halves for b in halves]
        self.weak = np.array([True, False, True, False])

    def test_only_complete_divider_warnings_qualify(self):
        mask = mark_edges(np.zeros((1, 96, 96)), self.cells, self.weak[None])[0]
        np.testing.assert_array_equal(div.missing(self.cells, mask), self.weak)
        mask[0, 0] = True
        self.assertIsNone(div.missing(self.cells, mask))
        self.assertIsNone(div.missing(self.cells, np.zeros_like(mask)))

    def test_perpendicular_strips_keep_both_arms(self):
        regions = list(div.regions(self.cells, (96, 96), 96))
        image = np.zeros((96, 96, 3), "B")
        image[48, :] = 255
        image[:, 48] = 255
        data = div.profiles(image, regions)
        out = div.outline((96, 96), regions, self.weak, data)
        self.assertEqual(out.sum(), 96)
        self.assertTrue(out[47, 48] and out[48, 47])

    def test_hidden_profiles_cannot_leak_into_predictions(self):
        rng = np.random.default_rng(42)
        data = rng.random((4, 4, 33), dtype="f")
        net = torch.nn.Flatten()
        before = div.predict(net, data, self.weak)
        data[self.weak] = 37
        np.testing.assert_array_equal(before, div.predict(net, data, self.weak))
        self.assertTrue((before[self.weak] == 0).all())

    def test_no_layout_preserves_incoming_results(self):
        row = (False, True, 100, 100, 90)
        result = div.extend(None, {42: {"exchange_extent": [row]}}, {})
        for key in div.METHODS:
            self.assertEqual(result[42][key], [row])
