import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_palette_transfer as palette


class PaletteTests(unittest.TestCase):
    def test_learn_local_color_support_in_partial_tiles(self):
        image = np.zeros((70, 84, 3), "B")
        image[:, 64:, 1] = 128
        local = palette.Palette.learn([image], [image])
        whole = palette.Palette.learn([image], [image], side=84)
        self.assertFalse(local.field(image).any())
        swapped = image.copy()
        swapped[65:, 70:] = 0
        self.assertEqual(local.field(swapped)[69, 80], 16)
        self.assertEqual(whole.field(swapped)[69, 80], 0)

    def test_validation_controls_both_scales(self):
        scales = palette.limits(np.array([[0.2, 2], [1, 1]]))
        np.testing.assert_allclose(scales, [2, 3])
        np.testing.assert_allclose(palette.limits(np.zeros((3, 2))), [0.8, 0.3])

    def test_disconnected_reflection_is_excluded(self):
        field = np.zeros((96, 96), "f")
        field[8:24, 8:24] = 3
        field[60:80, 60:80] = 2
        mask = palette.outlines(field, {})["direct"]
        self.assertTrue(mask[16, 16])
        self.assertFalse(mask[68, 68])
        self.assertFalse(palette.connected(mask, (0, 0)).any())

    def test_constant_field_is_finite(self):
        x = palette.features(np.zeros((32, 32), "f"))
        self.assertEqual(x.shape, (32, 32, 10))
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(x.any())

    def test_examples_reproducible_and_contain_both_classes(self):
        data = np.zeros((2, 96, 96, 3), "B")
        model = palette.Palette.learn(data, data)
        a, b = [palette.examples(model, data, 42, count=12) for _ in range(2)]
        np.testing.assert_array_equal(a, b)
        self.assertEqual(set(a[:, -1]), {0.0, 1.0})
        state = torch.get_rng_state()
        nets = [palette.fit(a, 7, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        x = torch.from_numpy(a[:4, :10])
        torch.testing.assert_close(nets[0](x), nets[1](x))

    def test_transferred_fit_excludes_target_alias_and_other_seed(self):
        root = Path("data/b")
        samples = {
            (root, 7): np.ones((2, 11)),
            (Path("data/c/../b"), 7): np.full((2, 11), 2),
            (Path("a"), 42): np.full((2, 11), 3),
            (Path("a"), 7): np.full((2, 11), 4),
        }
        with patch.object(
            palette, "fit", side_effect=lambda x, *args, **kwargs: x
        ) as fit:
            nets = palette.networks(samples, root, 7)
        self.assertEqual(fit.call_count, 3)
        self.assertTrue((nets["away"] == 4).all())
        self.assertTrue((nets["shuffled"] == 4).all())
        self.assertTrue((nets["home"] == 1).all())

    def test_existing_prediction_skips_image_read(self):
        row = (False, True, 10, 10, 8)
        with (
            patch.object(
                Path, "glob", return_value=[Path("test/logical_anomalies/x.png")]
            ),
            patch("normal_parts.data.read") as read,
        ):
            output = palette.review(
                Path("data"), {7: {"pair_transfer": [row]}}, (), {(Path("data"), 7): []}
            )
        read.assert_not_called()
        for value in output[7].values():
            self.assertEqual(value, [row])

    def test_pooled_fit_shares_one_model_per_seed(self):
        samples = {
            (Path("a"), 42): np.ones((2, 11)),
            (Path("b"), 42): np.ones((3, 11)),
            (Path("a"), 7): np.ones((4, 11)),
        }
        with patch.object(palette, "fit", side_effect=lambda x, s: (len(x), s)) as fit:
            result = palette.pooled(samples)
        self.assertEqual(fit.call_count, 2)
        self.assertEqual(result, {42: (5, 42), 7: (4, 7)})
