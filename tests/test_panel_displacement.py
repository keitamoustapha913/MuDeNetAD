import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import panel_displacement as panel
from normal_parts import panel_motion as motion


class PanelTests(unittest.TestCase):
    def test_learn_alignment_without_position_labels(self):
        state = torch.get_rng_state()
        y, x = np.indices((96, 96))

        def blob(dx):
            return np.uint8(255 * np.exp(-((x - 48 - dx) ** 2 + (y - 48) ** 2) / 128))

        def examples(offsets):
            return np.stack(
                [cv.cvtColor(blob(dx), cv.COLOR_GRAY2BGR) for dx in offsets]
            )

        train = examples(list(range(-15, 16, 2)) * 2)
        valid = examples([-12, 10, -8, 6, 12, -10, 8, -6])
        ref = blob(0)[24:72, 24:72].astype("f")
        errors = motion.explain(train, valid, (47.5, 47.5), ref)
        self.assertTrue(motion.predictable(*errors), errors)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_require_majority_gain_and_correct_pairing(self):
        self.assertFalse(motion.predictable(0, 0, 0))
        self.assertFalse(motion.predictable(1, 0.5, 1))
        self.assertFalse(motion.predictable(1, 0.1, 0.1))
        self.assertTrue(motion.predictable(1, 0.2, 0.3))

    def test_find_translated_panel(self):
        ref = np.random.default_rng(42).integers(0, 255, (54, 66), dtype="B")
        im = np.zeros((120, 140, 3), "B")
        im[36:90, 42:108] = ref[:, :, None]
        tile, frame = panel.locate(im, (70, 60), ref.astype("f"))
        np.testing.assert_allclose(frame[:, 2], [42, 36], atol=0.25)
        self.assertLess(float(cv.absdiff(tile[:, :, 0], ref).mean()), 3)

    def test_abstain_without_recurring_panels(self):
        self.assertIsNone(panel.Layout.learn(np.zeros((12, 96, 96, 3), "B"), []))

    def test_healthy_shifts(self):
        train = np.random.default_rng(42).random((20, 32, 32), dtype="f")
        val = train[:1] + 4
        mu, sd, limit = panel.envelope(train, np.concatenate([train, val]))
        self.assertTrue((sd >= 1).all())
        self.assertGreater(limit, 0)
        for offset in range(-3, 4):
            observed = np.roll(val[0], offset, axis=0)[3:-3]
            self.assertLessEqual(float(((observed - mu[3:-3]) / sd[3:-3]).max()), limit)

    def test_neural_support_required(self):
        tile = np.zeros((64, 64, 3), "B")
        tile[20:40:2] = 255
        group = (None, torch.zeros(32, 32, 3), torch.ones(32, 32, 3))
        stats = (np.zeros((64, 64)), np.ones((64, 64)), 1)
        self.assertIsNone(
            panel.strongest(lambda x: -torch.ones(1, 1, 32, 32), group, tile, stats)
        )

        def two(x):
            z = torch.zeros(1, 1, 32, 32)
            z[:, :, :3, :3] = 1
            z[:, :, 10:18, 10:18] = 1
            return z

        score, mask = panel.strongest(two, group, tile, stats)
        self.assertGreater(score, 1)
        self.assertEqual(mask.sum(), 256)
        self.assertEqual(mask[0, 0], 0)

    def test_existing_masks_have_priority(self):
        old = np.eye(2, dtype=bool)
        self.assertIs(panel.Inspector().predict(None, old), old)
