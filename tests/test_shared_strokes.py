import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_strokes as strokes


class StrokeTests(unittest.TestCase):
    def test_one_fit_for_five_banks(self):
        roots = [Path(f"bank{i}") for i in range(5)]

        def files(folder, pattern):
            self.assertEqual(pattern, "*.png")
            self.assertEqual(folder.name, "good")
            count = {"train": 105, "validation": 3}[folder.parent.name]
            return [folder / f"{i:03}.png" for i in range(count)]

        with (
            patch.object(Path, "glob", files),
            patch.object(strokes, "read", side_effect=lambda p: p),
            patch.object(strokes, "threadtrain") as fit,
            patch.object(strokes.Filaments, "calibrate") as cal,
            patch.object(strokes, "evaluate", return_value=["result"]) as evaluate,
        ):
            self.assertEqual(len(list(strokes.run(roots, 7))), 5)
        fit.assert_called_once()
        samples, seed = fit.call_args.args
        self.assertEqual((len(samples), seed), (480, 7))
        self.assertEqual(cal.call_count, 5)
        self.assertEqual(evaluate.call_count, 5)
        for root, call in zip(roots, cal.call_args_list, strict=True):
            frozen, bank, valid = call.args
            self.assertIs(frozen, fit.return_value.eval.return_value)
            self.assertEqual(
                bank, [root / "train/good" / f"{i:03}.png" for i in range(96)]
            )
            self.assertEqual(len(valid), 3)
            self.assertTrue(all(p.parent == root / "validation/good" for p in valid))

    def test_calibration_keeps_weights_and_adapts_to_image_size(self):
        net = torch.nn.Conv2d(6, 1, 1, stride=2).eval()
        before = net.weight.detach().clone()
        for h, w in [(96, 140), (111, 105)]:
            data = np.zeros((2, h, w, 3), "B")
            model = strokes.Filaments.calibrate(net, data, data)
            self.assertIs(model.net, net)
            self.assertEqual(model.reference.shape, ((h + 1) // 2, (w + 1) // 2))
            mask = model.options(data[0], np.zeros((h, w), bool))["complete"]
            self.assertFalse(mask.any())
            self.assertTrue(torch.equal(before, net.weight))
        with self.assertRaises(ValueError):
            strokes.Filaments.calibrate(net, data, [])

    def test_duplicate_roots_are_not_five_collections(self):
        with self.assertRaises(ValueError):
            list(strokes.run([Path("x")] * 5, 7))
