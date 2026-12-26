"""Average rotated responses before calibrating dim connected regions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .dim_repetition import DimRepetition
from .fine_surface_check import evaluate_detector
from .mobile_wave import evidence


class TurnedRepetition(DimRepetition):
    @torch.no_grad()
    def logits(self, image):
        x = evidence(image)
        return np.mean(
            [
                np.rot90(
                    self.net(torch.from_numpy(np.rot90(x, k).copy()[None]))[0].numpy(),
                    -k,
                )
                for k in range(4)
            ],
            0,
        )

    def masks(self, image):
        out = {}
        for (window, part), scores in self.parts(image):
            for split in ("train", "val", "pooled"):
                limits = (
                    self.limits[split]
                    if split != "pooled"
                    else np.maximum(self.limits["train"], self.limits["val"])
                )
                peak, mass, mean = np.array(scores) > limits
                for rule, keep in (
                    ("mass", mass),
                    ("strength", mass and mean),
                    ("peak", peak and mass),
                ):
                    if keep:
                        mask = out.setdefault(
                            f"{split}_{rule}", np.zeros_like(self.area)
                        )
                        mask[window] |= part
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = TurnedRepetition.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        seed,
    )
    if model is None:
        raise ValueError("No large moving region")
    report = evaluate_detector(root, model)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)
