import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_tint_context as tint


class TintTests(unittest.TestCase):
    def test_least_common_winner_follows_channel_permutations(self):
        image = np.zeros((80, 80, 3), "B")
        roi = np.ones((80, 80), bool)
        image[:40, :, 0] = 15
        image[40:, :, 1] = 12
        image[::8, ::8, 2] = 25
        for offset in range(3):
            rolled = np.roll(image, offset, axis=-1)
            gate = tint.calibrate([rolled], [rolled], roi)
            self.assertEqual(gate[0], (2 + offset) % 3)
            self.assertEqual(tint.predict(rolled, roi, gate, [], 12), (None, None))

    def test_no_evidence_abstains(self):
        image = np.zeros((80, 80, 3), "B")
        self.assertIsNone(tint.calibrate([image], [image], np.ones((80, 80), bool)))
        self.assertIsNone(tint.calibrate([image], [image], np.zeros((80, 80), bool)))

    def test_context_extends_only_connected_small_alarms(self):
        im = np.zeros((80, 80, 3), "B")
        im[10:20, 10:20, 0] = 30
        scores = np.full((40, 40), -1.0, "f")
        scores[5:10, 5:10] = 4
        scores[30:35, 30:35] = 4
        with patch.object(tint, "logits", return_value=scores):
            core, grown = tint.predict(
                im, np.ones((80, 80), bool), (0, 14, 10), [None], 20
            )
        self.assertTrue(core[14, 14])
        self.assertFalse(core[64, 64])
        self.assertFalse(grown[64, 64])
        self.assertGreater(grown.sum(), core.sum())

    def test_flat_input_has_finite_features(self):
        x = tint.features(np.zeros((80, 80, 3), "B"))
        self.assertEqual(x.shape, (80, 80, 24))
        self.assertTrue(np.isfinite(x).all())
