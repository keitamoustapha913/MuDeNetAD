import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import reciprocal_gap as gap
from normal_parts.reciprocal_gap_check import rotated


class GapTest(unittest.TestCase):
    def test_crop_respects_part_edges_and_axis(self):
        image = np.zeros((160, 320, 3), np.uint8)
        image[:, 48:240] = 255
        masks = np.zeros((2, 20, 20), bool)
        masks[0, :, 5] = True
        masks[1, :, 9] = True
        for axis in (False, True):
            source = image.swapaxes(0, 1) if axis else image
            left, right, data = gap.crop(source, masks, axis)
            self.assertEqual((left, right), (48, 240))
            self.assertEqual(data.shape, (40, 48, 3))
            self.assertTrue((data == 1).all())
        masks[1] = False
        self.assertIsNone(gap.crop(image, masks, False))

    def test_corruption_local_and_repeatable(self):
        clean = torch.zeros(16, 3, 32, 32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            changed, mask = gap.corrupt(clean)
        self.assertTrue(torch.equal(changed.any(1, keepdim=True), mask))
        self.assertFalse(clean.any())

    def test_rearranged_examples_keep_outside_intact(self):
        clean = torch.arange(16 * 3 * 32 * 32).reshape(16, 3, 32, 32).float()
        mask = torch.zeros(16, 1, 32, 32, dtype=torch.bool)
        mask[:, :, 5:15, 10:22] = True
        filled = torch.where(mask, -1.0, clean)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            mixed = gap.rearrange(clean, filled, mask)
        self.assertTrue(
            torch.equal(mixed[~mask.expand_as(clean)], clean[~mask.expand_as(clean)])
        )
        self.assertTrue((mixed != filled).any())
        self.assertTrue((mixed == -1).any())

    def test_peak_must_touch_positive_component_and_exceed_limit(self):
        logits = np.full((24, 32), -1.0)
        logits[2:6, 2:6] = 1
        logits[16:19, 16:19] = 1
        peaks = np.zeros_like(logits)
        peaks[0, 0] = 4
        peaks[3, 3] = 2
        self.assertIsNone(gap.outline(logits, peaks, 2))
        result = gap.outline(logits, peaks, 1)
        self.assertEqual(result.sum(), 16)
        self.assertTrue(result[2, 2])

    def test_training_is_local_and_batch_statistics_frozen(self):
        images = [np.ones((32, 32, 3), "f")] * 8
        state = torch.get_rng_state()
        net = gap.fit(images, 42, True, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(net.training)
        before = gap.scores(net, images[0])[0]
        gap.scores(net, images[0] * 2)
        np.testing.assert_array_equal(before, gap.scores(net, images[0])[0])

    def test_calibration_handles_shifted_logit_baseline(self):
        def fake(net, value):
            return np.full((16, 16), value), np.full((16, 16), value + 2)

        with patch.object(gap, "scores", side_effect=fake):
            self.assertEqual(gap.calibrate(None, [1.0, 3.0]), (5.0, 3.0))
            self.assertEqual(gap.calibrate(None, [-2.0, -1.0]), (1.0, 0.0))

    def test_existing_predictions_are_untouched(self):
        masks = np.zeros((11, 2, 20, 20), bool)
        masks[:, :, :, 2] = True
        image = np.zeros((160, 320, 3), np.uint8)
        altered = np.full_like(image, 255)

        def scores(net, a):
            values = a[:, :, 0]
            return values, values

        with (
            patch.object(gap, "fit", return_value=None),
            patch.object(gap, "scores", side_effect=scores),
        ):
            changes = gap.compare(
                [image] * 8, [image], [altered] * 2, masks, False, [False, True], 42
            )
        for result in changes.values():
            self.assertEqual(list(result), [0])
            self.assertTrue(result[0][:, 24:-24].all())
            self.assertEqual(result[0].sum(), 160 * 272)

    def test_rotation_keeps_histogram(self):
        image = np.arange(18 * 32 * 3).reshape(18, 32, 3)
        edited, target = rotated(image, 8)
        np.testing.assert_array_equal(np.sort(edited.ravel()), image.ravel())
        np.testing.assert_array_equal(edited[~target], image[~target])
        self.assertEqual(target.sum(), 64)
