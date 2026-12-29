import unittest

import numpy as np
import torch

from normal_parts import site_material_spread as spread


class MaterialSpreadTests(unittest.TestCase):
    def setUp(self):
        _, x = np.indices((24, 48))
        self.parts = [(x < 16, 4), ((x >= 16) & (x < 32), 7), (x >= 32, 0)]
        self.mobile = np.repeat(np.repeat(self.parts[2][0], 2, 0), 2, 1)

    def test_mobile_and_small_regions_excluded(self):
        parts = self.parts + [(np.eye(24, 48, dtype=bool), 9)]
        self.assertEqual(spread.participants(parts, self.mobile), [0, 1])
        self.assertEqual(spread.participants([], self.mobile), [])

    def test_no_pair_keeps_predictions(self):
        rows = [(True, False, 0, 0, 0)]
        self.assertEqual(
            spread.compare(self.parts[1:], self.mobile, None, 7, rows, None),
            dict.fromkeys(spread.METHODS, rows),
        )
        self.assertEqual(
            spread.extend(None, {7: {"relative_fallback": rows}}, {}, {})[7],
            dict.fromkeys(spread.METHODS, rows),
        )

    def test_nearest_band_first(self):
        x = np.indices((24, 48))[1].astype("f")
        fields = np.stack([np.zeros_like(x), x / 4, np.zeros_like(x)], -1)[None]
        model = (torch.nn.Identity(), 0.0, 1.0)
        p = spread.profile(model, fields, self.parts, 0, 1)
        self.assertEqual(p.shape, (1, 8))
        self.assertGreater(p[0, 0], p[0, -1])
        mirrored = [(mask[:, ::-1].copy(), code) for mask, code in self.parts]
        np.testing.assert_allclose(
            p, spread.profile(model, fields[:, :, ::-1].copy(), mirrored, 0, 1)
        )

    def test_control_erases_order(self):
        x = torch.arange(8, dtype=torch.float32)[None]
        self.assertTrue(
            torch.equal(
                spread.profile_input(x, True), spread.profile_input(x.flip(1), True)
            )
        )
        self.assertTrue(torch.equal(spread.profile_input(x, False), x))

    def test_simulations_distinguish_shift_mix_and_replacement(self):
        state = torch.get_rng_state()
        model = spread.train_spread(42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        x = torch.tensor([[1.0] * 4 + [0.0] * 4, [0.5] * 8, [1.0] * 8, [0.0] * 8])
        self.assertEqual(model(x).argmax(1).tolist(), [0, 1, 2, 0])

    def test_replacement_and_union_use_discovered_shapes(self):
        truth = [~self.mobile] * 3
        area = truth[0].sum()
        row = (False, True, 27, area, 12)
        flags = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], bool)
        result = spread.replace(self.parts, flags, [row] * 3, truth)
        self.assertEqual(result[0], row)
        self.assertEqual(result[1], (False, True, area // 2, area, area // 2))
        self.assertEqual(result[2], (False, True, area, area, area))
