import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_fine_change import FineChange


class FineChangeTests(unittest.TestCase):
    def setUp(self):
        self.blank = np.zeros((32, 32), np.float32)
        self.model = FineChange(self.blank, self.blank + 1, self.blank + 2)

    def test_self_exclusion_preserves_ties_and_training_floor(self):
        for values, expected in [
            ([1, 3, 7], [7, 7, 3]),
            ([1, 7, 7], [7, 7, 7]),
            ([1, 1, 7], [7, 7, 2]),
        ]:
            references = []

            def score(z, reference, references=references):
                references.append(reference[0, 0])
                return z

            self.model.reference = self.blank + 2
            with (
                patch.object(self.model, "score", score),
                patch.object(self.model, "strength", lambda z: z),
            ):
                self.model.calibrate([self.blank + v for v in values])
            self.assertEqual(references, expected)
            self.assertTrue((self.model.reference == 7).all())

    def test_only_connected_support_survives(self):
        self.model.limit = 5
        score = self.blank.copy()
        score[4:8, 5:14] = 2
        score[5, 7] = 6
        score[20:23, 20:24] = 3
        prior = self.blank.astype(bool)
        with patch.object(self.model, "score", return_value=score):
            result = self.model.predict(np.zeros((32, 32, 3), np.uint8), prior)
        self.assertEqual(result.sum(), 36)
        self.assertTrue(result[7, 13])
        self.assertIs(self.model.predict(None, result), result)

    def test_constant_reference_is_finite(self):
        image = np.zeros((32, 32, 3), np.uint8)
        model = FineChange.learn([image], [image, image], 7)
        self.assertTrue(np.isfinite(model.limit))
        self.assertFalse(model.predict(image, self.blank.astype(bool)).any())

    def test_requires_calibration_peers(self):
        with self.assertRaises(ValueError):
            FineChange.learn([self.blank], [self.blank], 42)
