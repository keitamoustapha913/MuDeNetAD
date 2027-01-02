import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import shared_patch_relevance as r
from normal_parts.shared_patch_relevance_audit import resample


class RelevanceTests(unittest.TestCase):
    def test_weights_ignore_ties_and_worse_predictions(self):
        e = np.float32([[0, 1, 1, 4, 2], [0, 2, 1, 1, 0]])
        np.testing.assert_array_equal(r.reliability(e), [0, 0, 0, 0.75, 1])

    def test_consistent_choice_requires_improvement_at_every_scale(self):
        better = np.float32([[2, 1], [0, 2]])
        self.assertEqual(r.reference_choice([better] * 4), "context")
        for bad in (better[::-1], np.ones_like(better)):
            self.assertEqual(r.reference_choice([better] * 3 + [bad]), "mix")

    def test_resampling_keeps_comparisons_paired(self):
        rows = np.float32([[2, 1], [4, 2], [8, 4], [32, 16]])
        self.assertEqual(resample(rows, draws=500), (0.5, 0.5, 0.5, 1.0))
        with self.assertRaises(ValueError):
            resample(rows[:0])
        with self.assertRaises(ValueError):
            resample(np.zeros_like(rows))

    def test_blending_retains_uncertainty_between_means(self):
        a, b = (0.0, 1.0), (4.0, 1.0)
        self.assertEqual(r.blend(a, b, 0), a)
        self.assertEqual(r.blend(a, b, 1), b)
        mu, s = r.blend(a, b, 0.5)
        self.assertAlmostEqual(mu, 2)
        self.assertAlmostEqual(s**2, 5)

    def test_mean_and_scale_are_independent_controls(self):
        ref = SimpleNamespace(normal=[(0.0, 2.0)])
        variants = dict(r.alternatives(ref, [(3.0, 4.0)], [1.0]))
        self.assertEqual(variants["center"], [(3.0, 2.0)])
        self.assertEqual(variants["scale"], [(0.0, 4.0)])
        self.assertEqual(variants["learned"], variants["context"])
        self.assertEqual(ref.normal, [(0.0, 2.0)])

    def test_trust_is_local_even_for_one_variant(self):
        ids = np.zeros((20, 30), "B")
        ids[:, 15:] = 1
        normal = r.m.moments([np.zeros_like(ids)], 2)
        other = r.m.moments([np.ones_like(ids)], 2)
        ref = SimpleNamespace(
            normal=normal, prototypes=[0, 1], select=lambda a, c: other
        )
        weights, errors = r.learn(ref, [(None, None, ids, None, None)])
        self.assertEqual(len(weights), 4)
        np.testing.assert_array_equal(weights[0][..., 0], ids)
        self.assertEqual(errors[0].shape, (2, 20, 30))

    def test_calibration_and_test_not_used_to_fit_reference_weights(self):
        labels = [Path(f"{i}.png") for i in range(310)]
        root = SimpleNamespace(glob=lambda pattern: labels)
        ref = SimpleNamespace(encode=lambda x: x)
        image = np.zeros((3, 4, 3), "B")
        with (
            patch.object(r.m, "read", return_value=image),
            patch.object(r.m, "describe", return_value=image),
        ):
            seen = [row[0] for row in r.observations(root, ref, "train/good")]
            self.assertEqual(seen, sorted(labels)[192:288])

    def test_only_collections_with_variants_are_reassessed(self):
        roots = list(map(Path, "abcde"))

        def collect(root):
            return (None, SimpleNamespace(groups=root == roots[2])), root, root

        with (
            patch.object(r.m, "collect", side_effect=collect),
            patch.object(r.m, "fit", return_value=None) as fit,
            patch.object(r, "compare", return_value=["active"]) as check,
        ):
            rows = list(r.run(roots))
            self.assertEqual(rows[2], "c active")
            self.assertEqual(rows.count("a no_variants"), 1)
            check.assert_called_once()
            for call in fit.call_args_list:
                self.assertEqual(call.args[0], tuple(roots))
            with self.assertRaises(ValueError):
                list(r.run(roots[:4] + [roots[0]]))
