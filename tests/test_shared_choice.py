import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_choice as choice


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.a = np.eye(5, dtype=bool)
        self.b = np.flipud(self.a)

    def options(self, scores, ratio=2):
        return dict(choice.choices([ratio], self.a, self.b, scores))

    def test_reject_inactive_regional_mask(self):
        for ratio in (0.8, 1):
            options = self.options([0.9, 0.2, 0.6], ratio)
            for mask in options.values():
                np.testing.assert_array_equal(mask, self.b)

    def test_compare_three_candidates(self):
        for i, correct in enumerate([self.a, self.b, self.a | self.b]):
            options = self.options(np.eye(3)[i])
            np.testing.assert_array_equal(options["choose"], correct)
            np.testing.assert_array_equal(options["union"], self.a | self.b)
            np.testing.assert_array_equal(options["fine_first"], self.b)

    def test_low_score_can_abstain(self):
        options = self.options([0.08, 0.1, 0.04])
        self.assertFalse(options["filter"].any())
        self.assertTrue(options["choose"].any())

    def test_empty_masks_do_not_trigger(self):
        empty = np.zeros_like(self.a)
        options = dict(choice.choices([0.7], self.a, empty, [1, 1, 1]))
        self.assertFalse(any(m.any() for m in options.values()))

    def test_known_overlap(self):
        self.assertAlmostEqual(choice.quality(self.a, self.b), 0.2)
        self.assertAlmostEqual(choice.quality(self.a, self.a), 1)

    def test_edit_uses_only_marked_pixels(self):
        im = np.full((100, 125, 3), 97, "B")
        for kind in (0, 1, 2):
            crop, target = choice.edit(im, 255 - im, np.random.default_rng(42), kind)
            self.assertEqual(target.any(), kind != 0)
            np.testing.assert_array_equal(crop[~target], im[~target])
            self.assertEqual((crop != im).any(), kind != 0)
        self.assertTrue((im == 97).all())

    def test_learn_quality_without_changing_rng(self):
        rows = [(np.array([i, 1], "f"), [1 - i, i, 0.4], True) for i in [0, 1] * 12]
        rng = torch.get_rng_state()
        model = choice.fit(rows, 42)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for i in (0, 1):
            self.assertEqual(choice.estimates(model, rows[i][0]).argmax(), i)

    def test_training_uses_source_sets(self):
        with (
            patch.object(choice, "exercises", return_value=[]) as ex,
            patch.object(choice, "fit"),
        ):
            choice.Selector.learn(None, None, ["a", "b", "c", "d"], 42)
            self.assertEqual([x.args[2] for x in ex.call_args_list], list("abcd"))

    def test_end_to_end_factory_keeps_target_out_of_selector(self):
        banks = [list(range(100 * i, 100 * i + 99)) for i in range(5)]
        with (
            patch.object(choice.pigment.Inspector, "learn") as prior,
            patch.object(choice.Selector, "learn") as fit,
        ):
            choice.Selector.from_images(banks[:4], banks[4], [901], 7)
            self.assertEqual(prior.call_args.args[1], banks[4][:96])
            self.assertEqual(prior.call_args.args[2], [901])
            self.assertEqual(fit.call_args.args[2], [b[:96] for b in banks[:4]])

    def test_reject_incomplete_source_banks(self):
        with self.assertRaises(ValueError):
            choice.Selector.from_images([range(90)] * 4, range(96), range(5))
