import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import texture_supports as supports
from normal_parts.texture_support_controls import gray
from normal_parts.texture_supports_results import validate


class TextureSupportTests(unittest.TestCase):
    def image(self):
        y, x = np.indices((240, 480))
        image = np.repeat(
            (((x // 4 + y // 4) % 2) * 255).astype("uint8")[..., None], 3, axis=2
        )
        for start in [40, 360]:
            image[50:190, start : start + 80] = [58, 112, 220]
        return image

    def test_invariant_input(self):
        image = self.image()
        np.testing.assert_array_equal(
            supports.channels(image), supports.channels(gray(image))
        )

    def test_learned_profile_tracks_two_supports_without_chroma(self):
        im = self.image()
        state = torch.get_rng_state()
        votes, model = supports.train([im, gray(im)], 42)
        self.assertEqual(votes, [2, 0])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        span = supports.bounds(im, model)
        self.assertEqual(span, supports.bounds(gray(im), model))
        left, right = span
        self.assertLess(abs(left - 60), 12)
        self.assertLess(abs(right - 180), 12)
        start, patch_image = supports.cropper(model)(im)
        self.assertEqual(start, left)
        self.assertEqual(patch_image.shape, (120, right - left, 3))
        self.assertEqual(supports.pair(supports.channels(np.rot90(im)))[0], 1)

    def test_no_pair_abstains(self):
        image = np.full_like(self.image(), 127)
        self.assertEqual(supports.train([image], 42), ([0, 0], None))
        self.assertIsNone(supports.bounds(image, np.ones((256, 256))))

    def test_no_dominant_axis_abstains(self):
        image = self.image()
        self.assertEqual(supports.train([image, np.rot90(image)], 42), ([1, 1], None))

    def test_reject_short_or_missing_span(self):
        scores = np.zeros((80, 160), "f")
        scores[:, 20:40] = 1
        scores[:, 80:110] = 1
        with patch.object(supports, "field", return_value=scores):
            self.assertIsNone(supports.cropper(None)(self.image()))

    def test_reject_invalid_votes(self):
        for votes in ([-1, 4], [1, 1], [2, 2], [0, 2]):
            with self.assertRaises(ValueError):
                validate({"count": 3, "votes": votes, "result": {"turns": 0}})
        self.assertIsNone(validate({"count": 3, "votes": [1, 1]}))
