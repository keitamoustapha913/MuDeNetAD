import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_pooled_patch import Envelope, examples, scores, transfer
from normal_parts.site_pooled_patch_check import benchmark, synthetic_control
from normal_parts.site_pooled_patch_local import LocalPeaks
from normal_parts.site_pooled_patch_report import collect, report, summarize


class PatchTransferTests(unittest.TestCase):
    def setUp(self):
        self.dark = np.full((32, 40, 3), 50, np.uint8)
        self.light = self.dark + 10
        self.reference = Envelope.learn([self.dark, self.light])

    def test_normal_ranges_and_local_excess(self):
        for image in (self.dark, self.dark + 5, self.light):
            x = self.reference.inputs(image)
            self.assertEqual(x.shape, (32, 40, 19))
            self.assertTrue(np.allclose(x[:, :, :8], 0, atol=1e-5))
        edited = self.light.copy()
        edited[10:20, 15:25, 2] = 255
        x = self.reference.inputs(edited)
        self.assertGreater(x[15, 20, 1], 1)
        self.assertEqual(x[0, 0, 1], 0)

    def test_seen_colors_can_move_but_new_chroma_is_unfamiliar(self):
        image = self.dark.copy()
        image[:, :20, 2] = 180
        ref = Envelope.learn([image, image], palette=True)
        moved = np.ascontiguousarray(image[:, ::-1])
        x = ref.inputs(moved)
        self.assertEqual(x.shape, (32, 40, 20))
        self.assertGreater(x[16, 30, 1], 1)
        self.assertEqual(x[16, 30, 16], 0)
        changed = moved.copy()
        changed[10:20, 25:35, 0] = 190
        self.assertGreater(ref.inputs(changed)[16, 30, 16], 1)
        ordinary = Envelope.learn([image, image]).inputs(changed)
        np.testing.assert_array_equal(
            np.delete(ref.inputs(changed), 16, axis=-1), ordinary
        )
        self.assertEqual(
            examples(ref, [image], 42, paired=True, hard_pairs=True).shape, (1, 512, 20)
        )

    def test_extreme_channel_differences_are_signed(self):
        red = self.dark.copy()
        red[:] = [255, 0, 255]
        green = self.light.copy()
        green[:] = [0, 255, 0]
        ref = Envelope.learn([red, red], palette=True)
        self.assertAlmostEqual(
            np.expm1(ref.inputs(green)[0, 0, 16]), 510 * np.sqrt(2), places=3
        )

    def test_surround_assigns_same_center_color_different_scores(self):
        red = self.dark.copy()
        red[:, :, 2] = 200
        change = self.dark.copy()
        change[14:17, 14:17] = red[14:17, 14:17]
        global_ref = Envelope.learn([self.dark, red], palette=True)
        reference = Envelope.learn([self.dark, red], surround=True)
        self.assertEqual(global_ref.inputs(change)[15, 15, 16], 0)
        self.assertEqual(reference.inputs(red)[15, 15, 16], 0)
        self.assertGreater(reference.inputs(change)[15, 15, 16], 1)
        self.assertEqual(
            reference.codes.indices(change)[15, 15],
            reference.codes.indices(self.dark)[15, 15],
        )
        repeat = Envelope.learn(iter([self.dark, red]), surround=True)
        np.testing.assert_array_equal(reference.inputs(change), repeat.inputs(change))

    def test_reject_ambiguous_or_empty_color_references(self):
        with self.assertRaises(ValueError):
            Envelope.learn([self.dark, self.light], palette=True, surround=True)
        with self.assertRaises(ValueError):
            Envelope.learn([], surround=True)
        with self.assertRaisesRegex(ValueError, "Masking"):
            benchmark([], mask_palette=True)

    def test_synthetic_peak_is_separate_from_thresholded_hit(self):
        mask = np.zeros(self.dark.shape[:2], bool)
        mask[5:9, 10:14] = True

        def maps(_):
            return [mask.astype(float)] * 2

        with (
            patch(
                "normal_parts.site_pooled_patch_check.images", return_value=[self.dark]
            ),
            patch(
                "normal_parts.site_pooled_patch_check.altered",
                return_value=(self.dark, mask),
            ),
        ):
            results = synthetic_control([], maps, [0.5, 1.0])
        np.testing.assert_array_equal(results, [[1, 1, 100], [1, 0, 0]])

    def test_paired_negatives_match_scales_without_changing_positive_samples(self):
        gradient = self.dark + np.arange(40, dtype=np.uint8)[None, :, None]
        reference = Envelope.learn([self.dark, gradient])
        images = [gradient, self.dark]
        control = examples(reference, images, 42)
        paired = examples(reference, images, 42, paired=True)
        self.assertTrue(torch.equal(control[:, 256:], paired[:, 256:]))
        self.assertFalse(torch.equal(control[:, :256, 8:16], control[:, 256:, 8:16]))
        self.assertTrue(torch.equal(paired[:, :256, 8:16], paired[:, 256:, 8:16]))
        self.assertTrue(torch.all(paired[:, :256, :8] == 0))

    def test_hard_examples_keep_the_same_locations_and_ordinary_draws(self):
        gradient = self.dark + np.arange(40, dtype=np.uint8)[None, :, None]
        reference = Envelope.learn([self.dark, gradient])
        image = gradient.copy()
        image[10:20, 10:25] = 200
        a = examples(reference, [image] * 3, 42, paired=True)
        b = examples(reference, [image] * 3, 42, paired=True, hard_pairs=True)
        self.assertTrue(torch.equal(a[:, :128], b[:, :128]))
        self.assertTrue(torch.equal(a[:, 256:384], b[:, 256:384]))
        self.assertTrue(torch.equal(b[:, :256, 8:16], b[:, 256:, 8:16]))
        self.assertGreater(b[:, 128:256, -3].mean(), a[:, 128:256, -3].mean())
        self.assertTrue(
            torch.equal(
                b, examples(reference, [image] * 3, 42, paired=True, hard_pairs=True)
            )
        )

    def test_hard_pairs_require_matched_negatives(self):
        with self.assertRaisesRegex(ValueError, "paired"):
            examples(self.reference, [self.dark], 42, hard_pairs=True)

    def test_target_examples_have_no_effect_on_learned_maps(self):
        source = examples(self.reference, [self.dark, self.light], 42)
        self.assertEqual(source.shape, (2, 512, 19))
        query = self.reference.inputs(self.light)
        state = torch.get_rng_state()
        first = transfer({"source": source, "held": source}, "held", 7)
        second = transfer({"source": source, "held": source * float("nan")}, "held", 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        a, b = scores(query, first)
        self.assertEqual(a.shape, b.shape)
        self.assertTrue(np.isfinite(b).all())
        np.testing.assert_array_equal(b, scores(query, second)[1])

    def test_duplicate_roots_are_not_independent(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            benchmark([Path("."), Path.cwd()])

    def test_reference_needs_variation_estimate(self):
        with self.assertRaises(ValueError):
            Envelope.learn([self.dark])


class TransferReportTests(unittest.TestCase):
    def test_false_alarms_affect_pool_but_not_defective_mean(self):
        rows = np.array([[1, 0, 0, 4, 0, 0], [1, 1, 1, 4, 4, 4], [0, 0, 0, 0, 4, 0]])
        result = summarize(rows)
        self.assertEqual(result["mean"], 50)
        self.assertEqual(result["pooled"], 50)
        self.assertEqual(result["overlap"], 1)
        self.assertEqual(result["healthy_alarms"], 1)
        self.assertAlmostEqual(summarize(rows[1:])["pooled"], 66.667)

    def test_reject_duplicate_and_unphysical_counts(self):
        line = "counts test good 000 " + str([[0, 0, 0, 0, 0, 0]] * 3)
        with self.assertRaises(ValueError):
            collect([line, line])
        with self.assertRaises(ValueError):
            collect(["counts test good 000 " + str([[0, 0, 0, 0, 0, 1]] * 3)])
        with self.assertRaises(ValueError):
            report(collect([]))


class LocalPeaksTests(unittest.TestCase):
    def test_equal_response_counts_more_in_stable_area(self):
        low = np.zeros((32, 40, 3), np.float32)
        high = low.copy()
        high[:, :20, 0] = 4
        low[:, :20, 0] = -4
        reference = LocalPeaks([low, high])
        test = np.ones((32, 40), np.float32)
        result = reference.score([test, test, test])
        self.assertTrue(np.isfinite(result).all())
        self.assertLess(result[10, 5, 0], result[10, 35, 0])
        np.testing.assert_array_equal(result[:, :, 1], result[:, :, 2])
        self.assertEqual(result[10, 5, 1], result[10, 35, 1])

    def test_invalid_support_widths(self):
        for width in (-1, 0, 2):
            with self.assertRaisesRegex(ValueError, "Support width"):
                benchmark([], support=width)

    def test_requires_multiple_maps(self):
        with self.assertRaises(ValueError):
            LocalPeaks([np.zeros((20, 30, 3))])
