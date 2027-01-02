import unittest

import numpy as np
import torch

from normal_parts.shared_palette_refine import cutoff, rim, variants
from normal_parts.shared_palette_refine_report import unpack


class RefineTests(unittest.TestCase):
    def test_equal_scores_are_never_split(self):
        self.assertEqual(cutoff([5, 4, 4, 1], [1, 1, 0, 0]), 5)
        self.assertEqual(cutoff([1, 1], [1, 0]), np.inf)

    def test_cutoff_can_recover_after_bad_prefix(self):
        self.assertEqual(cutoff([5, 4, 3, 2, -1], [0, 1, 1, 1, 1], 0.75), 2)
        self.assertEqual(cutoff([], []), np.inf)

    def test_rim_excludes_interiors_and_background(self):
        scores = torch.zeros(2, 5, 5)
        scores[0, 1:4, 1:4] = 1
        scores[1] = 1
        edge = rim(scores)
        self.assertEqual(edge.sum(), 8)
        self.assertFalse(edge[0, 2, 2])
        self.assertFalse(edge[1].any())

    def test_growth_requires_overlap_and_strength(self):
        prior = np.zeros((8, 8), bool)
        prior[1, 1] = True
        outline = prior.copy()
        outline[1, 2:6] = True
        outline[7, 7] = True
        strong = outline.copy()
        strong[1, 4] = False
        opts = variants(prior, outline, prior, strong)
        self.assertEqual(opts["union"].sum(), 6)
        self.assertEqual(opts["touch"].sum(), 5)
        self.assertEqual(opts["confident"].sum(), 4)
        self.assertEqual(opts["edge"].sum(), 2)
        self.assertEqual(opts["agreement"].sum(), 1)
        self.assertTrue(all(m[1, 1] for m in opts.values()))

    def test_empty_prior_cannot_create_refinement(self):
        empty = np.zeros((8, 8), bool)
        opts = variants(empty, ~empty, ~empty, ~empty)
        for key in ["touch", "agreement", "confident", "edge"]:
            self.assertFalse(opts[key].any())
        self.assertTrue(opts["empty"].all())

    def test_unpack_checks_size_and_trims_padding(self):
        a = np.eye(3, dtype=bool)
        np.testing.assert_array_equal(unpack(np.packbits(a), a.shape), a)
        with self.assertRaises(ValueError):
            unpack(np.packbits(a), (9, 9))
