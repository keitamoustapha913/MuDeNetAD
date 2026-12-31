import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import blemish
from normal_parts import surface_choice as choice


class ChoiceTests(unittest.TestCase):
    def test_abstain_without_competing_regions(self):
        images = np.zeros((10, 80, 80, 3), np.uint8)
        with patch.object(choice, "fit", side_effect=AssertionError):
            for value in (0, 255):
                images[:, :, :, 2] = value
                self.assertIsNone(blemish.region(images))

    def test_normalize_by_supported_pixels_and_abstain_on_ties(self):
        self.assertEqual(choice.best([[70, 80, 100], [8, 8, 10]]), 1)
        self.assertIsNone(choice.best([[7, 7, 10], [60, 80, 100]]))
        self.assertIsNone(choice.best([[1, 2, 4], [0, 2, 2]]))

    def test_edit_pairs_are_seeded_and_preserve_images(self):
        images = np.full((3, 80, 80, 3), 140, np.uint8)
        region = np.ones((80, 80), bool)

        def sample():
            return choice.examples(images, region, np.random.default_rng(42), 10)

        values = sample()
        np.testing.assert_array_equal(values, sample())
        self.assertEqual(values.shape, (10, 2, 16, 21))
        self.assertTrue(np.all(images == 140))
        self.assertTrue(np.all(values[:, 0, :, 3:] == 0))
        self.assertTrue(np.any(values[:, 1, :, 3:] != 0))

    def test_fit_does_not_change_downstream_initialization(self):
        samples = np.ones((10, 2, 16, 21), "f")
        samples[:, 0] *= -1
        state = torch.get_rng_state()
        net = choice.fit([samples], 7, steps=15)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(choice.accuracy(net, samples), [160, 160, 160])

    def test_images_held_out_from_classifier_training(self):
        images = np.arange(20)[:, None, None, None]
        regions = [0, 1]
        seen = []

        def sample(images, region, rng, num):
            seen.append(set(images.ravel()))
            return np.ones((1, 2, 16, 21), "f")

        with (
            patch.object(choice, "examples", side_effect=sample),
            patch.object(choice, "fit", return_value=torch.nn.Linear(21, 1)),
        ):
            choice.choose(images, regions, 42)
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[2], seen[3])
        self.assertFalse(seen[0] & seen[2])
        self.assertEqual(seen[0] | seen[2], set(range(20)))

    def test_decision_is_independent_of_old_smoothness_rule(self):
        images = np.zeros((10, 80, 160, 3), np.uint8)
        first = np.indices((80, 160))[1] < 80
        second = ~first
        with (
            patch.object(blemish, "smoothest", side_effect=AssertionError),
            patch.object(choice, "compartments", return_value=(0, [second, first])),
            patch.object(choice, "choose", return_value=(1, [], [])) as decide,
        ):
            self.assertIs(blemish.region(images, 7), second)
            self.assertEqual(decide.call_args.args[2], 7)

    def test_score_uses_only_pixels_inside_region(self):
        images = np.full((2, 80, 80, 3), 140, np.uint8)
        left = np.indices((80, 80))[1] < 40
        support = (~left).astype("f")
        with (
            patch.object(choice, "split", return_value=(images[0], support)),
            self.assertRaisesRegex(ValueError, "No edit"),
        ):
            choice.examples(images, left, np.random.default_rng(42), 10)
