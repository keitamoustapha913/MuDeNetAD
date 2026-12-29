import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.site_pooled_patch import Envelope, examples, scores, transfer
from normal_parts.site_pooled_patch_check import benchmark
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
