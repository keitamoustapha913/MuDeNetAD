import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_attachment_identity as identity


class AttachmentIdentityTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((256, 320, 3), 50, "B")
        self.pairs = np.array([[[60, 80], [180, 80]], [[60, 170], [236, 170]]], float)
        for start, end in self.pairs.astype(int):
            cv.line(self.image, start, end, (140,) * 3, 16)
            cv.rectangle(self.image, start - [0, 19], start + [26, 19], (230,) * 3, -1)

    def test_examples_follow_orientation_and_preserve_endpoint_labels(self):
        data = identity.examples([self.image], self.pairs[None], 20)
        rotated = cv.rotate(self.image, cv.ROTATE_90_CLOCKWISE)
        pairs = self.pairs[..., ::-1].copy()
        pairs[..., 0] = 255 - pairs[..., 0]
        np.testing.assert_array_equal(
            data, identity.examples([rotated], pairs[None], 20)
        )
        self.assertEqual(data.shape, (4, 57, 119))
        self.assertTrue((data[:2, 28, 54] > data[2:, 28, 54]).all())

    def test_identity_scores_are_repeatable(self):
        data = identity.examples([self.image], self.pairs[None], 20)
        state = torch.random.get_rng_state()

        def infer():
            return identity.score(identity.fit(data, 7, steps=3), data)

        scores = infer()
        self.assertEqual(scores.shape, (2, 2))
        np.testing.assert_allclose(scores, infer())
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_only_one_shortened_part_with_reversed_identity_is_selected(self):
        patterns = np.zeros((2, 49, 106), bool)
        patterns[:, 8:41, :13] = True
        patterns[:, 16:33, 13:59] = True
        patterns[1, 16:33, 59:86] = True
        detector = (None, None, None, 20, patterns)
        with patch.object(identity, "fit"):
            review = identity.train_review([self.image], self.pairs[None], detector, 7)
        grid = np.zeros((2, 49, 106, 2))
        grid[:, 24, 5] = [[90, 170], [90, 80]]
        grid[:, 24, 25] = grid[:, 24, 5] + [40, 0]

        def check(lengths):
            return review(self.image, (None, np.array(lengths), grid))

        with patch.object(identity, "score", return_value=np.array([[1, -1]])):
            self.assertIsNone(check([86, 58]))
            self.assertIsNone(check([58, 58]))
            self.assertIsNone(check([68, 40]))
            self.assertIsNone(check([86, 40]))
            mask = check([68, 58])
            self.assertTrue(mask[170, 45])
            self.assertFalse(mask[80].any())
            self.assertFalse(mask[170, 120])
        with patch.object(identity, "score", return_value=np.array([[-1, -1]])):
            self.assertIsNone(check([68, 58]))

    def test_no_attachment_shape_declines_before_training(self):
        patterns = np.ones((2, 49, 106), bool)
        self.assertIsNone(
            identity.train_review(
                [], self.pairs[None], (None, None, None, 20, patterns), 7
            )
        )
