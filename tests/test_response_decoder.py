import copy
import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts.response_decoder import Decoder, decode, modify, relative
from normal_parts.response_decoder_results import audit, shape_stats
from normal_parts.spatial_response import NormalResponse


class DecoderTest(unittest.TestCase):
    def test_edit_is_local_and_reproducible(self):
        image = np.random.default_rng(42).integers(
            256, size=(110, 180, 3), dtype=np.uint8
        )
        edited, mask = modify(image, np.random.default_rng(4))
        other, target = modify(image, np.random.default_rng(4))
        self.assertTrue(mask.any())
        self.assertTrue((edited[mask] != image[mask]).any())
        outside = cv.dilate(np.uint8(mask), np.ones((9, 9), "uint8")) == 0
        np.testing.assert_array_equal(image[outside], edited[outside])
        np.testing.assert_array_equal(edited, other)
        np.testing.assert_array_equal(mask, target)

    def test_relative_features_preserve_direction(self):
        profile = NormalResponse(np.zeros(2), np.ones(2))
        x = np.array([-2.0, 3.0])
        data = relative(profile, x)
        np.testing.assert_array_equal(data[:2], x)
        np.testing.assert_allclose(np.sinh(data[2:]), x)

    def test_control_ignores_reference_and_training_preserves_data(self):
        x = torch.randn(4, 36, 8, 8)
        initial = x.clone()
        y = torch.rand(4, 1, 8, 8)
        nets = [Decoder.fit([(x, y)], 7, spatial=False, steps=2) for _ in range(2)]
        torch.testing.assert_close(x, initial)
        data = x[0].permute(1, 2, 0).numpy()
        result = nets[0].field(data)
        altered = data.copy()
        altered[:, :, 18:] = 1e3
        np.testing.assert_array_equal(result, nets[1].field(altered))
        np.testing.assert_array_equal(x, initial)

    def test_disconnected_foreground_and_negative_peak(self):
        field = np.full((20, 30), -8.0, "f")
        field[2:7, 2:7] = 5
        field[12:18, 16:23] = 3
        for offset in (0, -10):
            peak, single, all_mask = decode(field + offset, (40, 60))
            self.assertAlmostEqual(peak, 5 + offset, places=5)
            self.assertTrue(single[8, 8])
            self.assertFalse(single[28, 38])
            self.assertFalse((single & ~all_mask).any())
            self.assertEqual(all_mask[28, 38], offset == 0)

    def test_statistics_condition_on_overlap(self):
        result = shape_stats([(2, 1, 4, 1), (3, 0, 10, 1)])
        self.assertEqual(result, {"size_ratio": 2, "precision": 0.25, "recall": 0.5})
        self.assertEqual(shape_stats([]), {})

    def test_reject_inconsistent_superset(self):
        record = {
            "validation": [{"plain": 1, "relative": 2, "shifted": 3}],
            "stress": {},
            "images": {
                "i": [
                    7,
                    {
                        "plain": [2, 1, 2, 3, 5],
                        "relative": [1, 2, 4, 4, 6],
                        "shifted": [1, 2, 4, 4, 6],
                    },
                ]
            },
        }
        old = copy.deepcopy(record)
        audit(record, old)
        record["images"]["i"][1]["relative"][-1] = 5
        with self.assertRaises(ValueError):
            audit(record, old)
