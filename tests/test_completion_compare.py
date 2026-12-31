import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from completion_check import evaluate
from completion_compare import summarize


class Flat(torch.nn.Module):
    def forward(self, x):
        return torch.ones_like(x[:, :1])


class ArchiveTests(unittest.TestCase):
    def test_matched_input_and_extra_controls(self):
        image = np.zeros((80, 80, 3), "B")
        mask = np.zeros(image.shape[:2], bool)
        mask[35:45, 35:45] = True
        empty = np.zeros_like(mask)
        keys = ["good/a", "logical_anomalies/b", "structural_anomalies/c"]
        data = (
            json.dumps(["p", 42, keys]).encode()
            + b"\n"
            + np.packbits([empty, mask, mask]).tobytes()
        )
        table = "p good/a 0 0 0 0 0\np logical_anomalies/b 100 100 100 100 100\np structural_anomalies/c 100 100 100 100 100"
        with (
            patch("completion_check.lzma.open", return_value=io.BytesIO(data)),
            patch("completion_check.read", return_value=image),
            patch("completion_check.load_mask", return_value=mask),
            patch.object(Path, "read_text", return_value=table),
        ):
            raw = evaluate(
                Flat(),
                None,
                [Path("p")],
                reference_loader=lambda _: [image] * 7,
                paired_net=Flat(),
            )
            name, seed, n, result = summarize(raw)
            self.assertEqual((name, seed, n), ("p", 42, 2))
            self.assertEqual(result["maximum"], result["prior"])
            self.assertEqual(result["paired"], result["half"])
            self.assertLess(result["paired"][0]["combined"][0], 100)
            raw[2][keys[-1]]["maximum"] = [100, 100, 105]
            with self.assertRaisesRegex(ValueError, "Non-nested"):
                summarize(raw)
