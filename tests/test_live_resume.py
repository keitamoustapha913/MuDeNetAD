import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import live_layout
from normal_parts import live_resume as lr
from normal_parts.live_evaluate import report


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.directory = base / "checkpoint"
        self.roots = [base / name for name in ("left", "middle", "right")]
        self.prepared = {}
        rng = np.random.default_rng(42)
        for i, root in enumerate(self.roots):
            train = rng.normal(size=(30, 4, 3)).astype("f") + i
            self.prepared[root] = (Mock(), {"train": train})
            for group in lr.GROUPS:
                image = np.zeros((16, 20, 3), "B")
                if group != "good":
                    image[2:8, 3:10] = 255
                    folder = root / "ground_truth" / group / "00"
                    folder.mkdir(parents=True)
                    cv.imwrite(str(folder / "000.png"), image)
                folder = root / "test" / group
                folder.mkdir(parents=True)
                cv.imwrite(str(folder / "00.png"), image)
            for split in ("train", "validation"):
                folder = root / split / "good"
                folder.mkdir(parents=True)
                cv.imwrite(str(folder / "00.png"), image)
        self.model = Mock()
        self.model.predict.side_effect = lambda image: image[:, :, 0] > 127

    def test_interruption_restores_training_inputs_and_skips_completed_model(self):
        with patch.object(
            live_layout, "prepare", side_effect=lambda root, seed: self.prepared[root]
        ) as prepare:
            with (
                patch.object(lr, "fit_one", side_effect=[self.model, InterruptedError]),
                self.assertRaises(InterruptedError),
            ):
                lr.resume(self.roots, 42, self.directory)
            self.assertTrue((self.directory / "product-0.counts").exists())
            self.assertFalse((self.directory / "product-1.counts").exists())
            prepare.reset_mock()
            with patch.object(lr, "fit_one", return_value=self.model) as fit:
                restored = lr.resume(self.roots, 42, self.directory)
                self.assertEqual([c.args[3] for c in fit.call_args_list], [1, 2])
                self.assertEqual(
                    [c.args[0] for c in prepare.call_args_list], self.roots[1:]
                )
                cached = fit.call_args.args[1][0]
                self.assertIsNone(cached[0])
                self.assertEqual(set(cached[1]), {"train"})
                expected = self.prepared[self.roots[0]][1]["train"]
                np.testing.assert_array_equal(cached[1]["train"], expected, strict=True)
                fit.reset_mock()
                self.assertEqual(restored, lr.resume(self.roots, 42, self.directory))
                fit.assert_not_called()
                uninterrupted = lr.resume(
                    self.roots, 42, self.directory.parent / "complete"
                )
                self.assertEqual(restored, uninterrupted)
                self.assertEqual(report(restored), report(uninterrupted))

    def test_incompatible_inputs_and_corrupt_counts_are_rejected(self):
        with (
            patch.object(
                live_layout,
                "prepare",
                side_effect=lambda root, seed: self.prepared[root],
            ),
            patch.object(lr, "fit_one", return_value=self.model),
        ):
            lr.resume(self.roots, 42, self.directory)
        for roots, seed in [(self.roots, 7), (self.roots[::-1], 42)]:
            with self.assertRaisesRegex(ValueError, "changed"):
                lr.resume(roots, seed, self.directory)
        for path in [
            self.roots[1] / "train/good/00.png",
            self.roots[0] / "ground_truth/logical_anomalies/00/000.png",
        ]:
            original = path.read_bytes()
            path.write_bytes(original + b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                lr.resume(self.roots, 42, self.directory)
            path.write_bytes(original)
        (self.directory / "product-1.counts").write_bytes(
            (self.directory / "product-0.counts").read_bytes()
        )
        with self.assertRaisesRegex(ValueError, "Damaged"):
            lr.resume(self.roots, 42, self.directory)

    def test_one_target_uses_the_same_other_collections_as_the_joint_fit(self):
        prepared = list(self.prepared.values())
        with (
            patch.object(live_layout, "load_normals"),
            patch.object(live_layout.Layout, "fit") as fit,
        ):
            live_layout.fit_prepared(self.roots, prepared, 42)
            previous = fit.call_args_list[1].args[3]
            fit.reset_mock()
            live_layout.fit_prepared(self.roots, prepared, 42, indices=[1])
            fit.assert_called_once()
            self.assertIs(fit.call_args.args[2], prepared[1])
            sources = fit.call_args.args[3]
            self.assertEqual(len(sources), 2)
            for (a, y), (b, z) in zip(previous, sources, strict=True):
                torch.testing.assert_close(y, z, rtol=0, atol=0)
                torch.testing.assert_close(a.features, b.features, rtol=0, atol=0)
                torch.testing.assert_close(a.predictions, b.predictions, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                live_layout.fit_prepared(self.roots, prepared, 42, indices=[-1])
