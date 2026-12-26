import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.spill import coherence, correct, fit, segments


class SpillTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((96, 96), bool)
        self.mask[24:72, 16:80] = True
        self.image = np.zeros((96, 96, 3), np.uint8)
        self.image[:, ::4] = 180

    def test_texture_peak_and_rotation(self):
        score = coherence(self.image, self.mask)
        self.assertGreater(score, coherence(np.zeros_like(self.image), self.mask))
        self.assertAlmostEqual(
            float(score),
            float(coherence(np.rot90(self.image), np.rot90(self.mask))),
            delta=0.01,
        )

    def test_correction_only_removes_pixels_after_gate(self):
        net = Mock()
        net.limit = coherence(self.image, self.mask)
        self.assertIs(correct(net, self.image, self.mask), self.mask)
        net.response.assert_not_called()
        net.limit = 0
        p = np.zeros_like(self.mask, dtype="f")
        p[:40] = 0.8
        net.response.return_value = p
        np.testing.assert_array_equal(
            correct(net, self.image, self.mask),
            self.mask & (np.indices(p.shape)[0] >= 38),
        )

    def test_missing_examples_and_empty_warnings(self):
        self.assertIsNone(fit([np.zeros_like(self.image)], 7))
        empty = np.zeros_like(self.mask)
        self.assertIs(correct(Mock(), self.image, empty), empty)

    def test_candidate_features_are_finite(self):
        image = np.random.default_rng(42).integers(
            0, 200, self.image.shape, dtype=np.uint8
        )
        image[:45] = 20
        found = list(segments(image, self.mask))
        self.assertTrue(found)
        for box, part, row in found:
            self.assertTrue(self.mask[box][part].all())
            self.assertTrue(np.isfinite(row).all())

    def test_only_largest_spill_loses_its_core(self):
        from normal_parts.spill import remove_core

        proposal = np.zeros_like(self.mask)
        proposal[24:35, 16:40] = True
        proposal[50:58, 70:80] = True
        result = remove_core(self.mask, proposal)
        self.assertTrue(result[50:58, 70:80].all())
        self.assertTrue(result[33:35, 16:40].all())
        self.assertFalse(result[24:33, 16:38].any())
