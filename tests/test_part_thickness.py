from unittest import TestCase

import numpy as np

from normal_parts.part_thickness import Thickness, chroma


class ThicknessTests(TestCase):
    def test_gray_training_abstains(self):
        im = np.full((32, 32, 3), 128, np.uint8)
        self.assertFalse(chroma(im).any())
        self.assertIsNone(Thickness.learn([im], [im]))

    def test_overlapping_evidence_needed(self):
        im = np.zeros((80, 80, 3), np.uint8)
        im[10:30, 10:30, 0] = 100
        im[50:58, 20:64, 0] = 100
        model = Thickness({"a": [10, 7.8], "b": [20, 7.8], "c": [30, 7.8]})
        masks = model.masks(im)
        self.assertTrue(masks["agreement_1.0"][20, 20])
        self.assertFalse(masks["agreement_1.0"][54, 40])
        im[:, :, 0] //= 6
        self.assertNotIn("agreement_1.0", model.masks(im))
