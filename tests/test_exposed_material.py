import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import exposed_material as exposed
from normal_parts.live_composition_check import exposure_rows


class ExposedTests(unittest.TestCase):
    def test_examples_keep_negatives_and_leave_training_photos_intact(self):
        images = np.full((2, 12, 12, 3), 200, "B")
        masks = np.ones((2, 12, 12), "f")
        x, y = exposed.examples(images, masks, np.random.default_rng(42))
        self.assertTrue((x[:4] != 200).all())
        self.assertTrue((x[-2:] == 200).all())
        self.assertFalse(y[-2:].any())
        self.assertTrue((images == 200).all())
        self.assertTrue(masks.all())

    def test_need_both_models_above_limit_and_touching_shade(self):
        first = np.array([True, True, False])
        second = np.array([False, True, True])
        self.assertTrue(exposed.combine(first, [first, second], [1, 1]).all())
        self.assertFalse(exposed.combine(first, [first, second], [1, 2]).any())
        self.assertFalse(exposed.combine(~second, [first, second], [0, 0]).any())

    def test_deterministic_training_without_rng_side_effects(self):
        im = np.full((36, 32, 3), 180, "B")
        inside = np.ones(im.shape[:2], bool)
        inside[:4] = False
        state = torch.get_rng_state()

        def train():
            return exposed.learn([im], np.s_[:, :], inside, (100, 90), 42, steps=2)

        result = train()(im)
        np.testing.assert_array_equal(result, train()(im))
        self.assertFalse(result[:4].any())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_revise_only_a_smaller_existing_warning(self):
        prior = np.array([[True, False, False, False]] * 4)
        blank = np.zeros_like(prior)

        def shade(image, empty):
            return ~empty

        def model(image):
            return image

        with (
            patch.object(
                exposed.sg, "prepare", return_value=(np.s_[:, :], ~blank, (30, 100))
            ),
            patch.object(exposed, "learn", return_value=model),
        ):
            check = exposed.fit([blank], [blank], prior, shade, 42)
        self.assertIs(check(~blank, blank), blank)
        self.assertIs(check(prior, prior), prior)
        np.testing.assert_array_equal(check(~blank, prior), ~blank)

    def test_replay_checks_counts_and_both_area_limits(self):
        report = {"p": {"proposals": {"a": [10, [5, 4, 8]]}}}
        for previous in [0, 2, 8, 11]:
            rows = {"p": {"a": (5, [[0, previous]])}}
            got = exposure_rows(rows, report)["p"]["a"][1][-1]
            self.assertEqual(got, [4, 8] if previous == 2 else [0, previous])
        with self.assertRaises(ValueError):
            exposure_rows({"p": {"a": (9, [[0, 2]])}}, report)

    def test_partial_control_only_edits_the_selected_half(self):
        from normal_parts.exposed_material_check import controls

        image = np.full((48, 48, 3), 200, "B")
        area = np.ones(image.shape[:2], bool)

        def model(im):
            return im[:, :, 0] < 180

        def run():
            return controls(
                [image], [model, model], (np.s_[:, :], area, (100, 90)), partial=True
            )

        scores = run()
        self.assertEqual(scores, run())
        self.assertGreater(scores[-1], 0.8)
        self.assertTrue((image == 200).all())
