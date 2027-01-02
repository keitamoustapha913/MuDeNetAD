import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from normal_parts.shared_patch_transfer import (
    Reference,
    describe,
    features,
    fit,
    maps,
    sample,
)
from normal_parts.shared_patch_transfer_report import collect, run


class TransferTests(unittest.TestCase):
    def test_constant_region_is_finite(self):
        image = np.full((240, 320, 3), 130, "B")
        x = describe(image)
        self.assertEqual(x.shape, (120, 160, 6))
        ref = Reference.learn(np.stack([x, x]))
        np.testing.assert_array_equal(ref.residual(x), 0)
        self.assertTrue(np.isfinite(ref.transform).all())

    def test_joint_changes_are_more_familiar(self):
        normal = np.zeros((20, 1, 1, 6), "f")
        normal[:, 0, 0, :2] = np.linspace(-1, 1, 20)[:, None]
        ref = Reference.learn(normal)
        common = normal[-1].copy()
        rare = common.copy()
        rare[:, :, 1] *= -1
        self.assertGreater(
            np.linalg.norm(ref.residual(rare)), np.linalg.norm(ref.residual(common))
        )

    def test_positions_follow_grid(self):
        values = np.zeros((8, 12, 6), "f")
        np.testing.assert_array_equal(features(values)[2, 6, 6:], [0.5, 0.25])

    def test_matched_sampling_between_methods(self):
        x = np.random.default_rng(42).standard_normal((4, 40, 40, 6)).astype("f")
        raw = sample(x, None)
        rel = sample(x, Reference.learn(x))
        self.assertEqual(raw.shape, (4096, 8))
        np.testing.assert_array_equal(raw[:, 6:], rel[:, 6:])

    def test_exclusion_removes_entire_product(self):
        groups = [np.full((6, 8), i, "f") for i in range(5)]
        with patch("normal_parts.shared_patch_transfer.model") as train:
            fit(groups, 42, omit=2)
            x, seed = train.call_args.args
            self.assertEqual(set(x[:, 0]), {0, 1, 3, 4})
            self.assertEqual(seed, 42)
            self.assertEqual(len(x), 24)
        with self.assertRaises(ValueError):
            fit(groups, 42, omit=-1)

    def test_no_duplicate_collections(self):
        with self.assertRaises(ValueError):
            next(run([Path(".")] * 5))

    def test_reference_and_model_have_separate_examples(self):
        root = Path("imaginary")
        names = [Path(f"{i:03}.png") for i in range(192)]
        with (
            patch.object(Path, "glob", return_value=names[:191]),
            self.assertRaises(ValueError),
        ):
            collect(root)

        def synthetic(path):
            return np.full((32, 32, 6), int(path.stem), dtype="f")

        with (
            patch.object(Path, "glob", return_value=names),
            patch(
                "normal_parts.shared_patch_transfer_report.read", side_effect=synthetic
            ),
            patch(
                "normal_parts.shared_patch_transfer_report.describe",
                side_effect=lambda x: x,
            ),
        ):
            reference, raw, _ = collect(root)
        np.testing.assert_allclose(reference.center, 47.5)
        self.assertEqual(raw[:, 0].min(), 96)
        self.assertEqual(raw[:, 0].max(), 191)

    def test_scoring_uses_reference_only_for_relative_inputs(self):
        x = np.ones((5, 7, 6), "f")
        ref = Reference.learn(np.stack([x, x]))

        def first(data):
            return data[:, :, 0]

        scores = maps(x, ref, {"raw_shared": first, "excluded": first})
        np.testing.assert_allclose(scores["distance"], 0)
        np.testing.assert_allclose(scores["excluded"], np.log(2))
        np.testing.assert_allclose(scores["raw_shared"], np.logaddexp(0, 1))
