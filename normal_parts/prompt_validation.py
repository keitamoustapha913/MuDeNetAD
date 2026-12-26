"""Measure recovery of perturbed masks on held-out good photos."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .discontinuity import SurfaceNet
from .prompt_outline import bank, example


def dice(pred, truth):
    denom = pred.sum((1, 2)) + truth.sum((1, 2))
    if not denom.all():
        raise ValueError("Empty example")
    return float((2 * (pred & truth).sum((1, 2)) / denom).mean())


@torch.no_grad()
def check(root, folder):
    rng = np.random.default_rng(0)
    tiles = bank(load_normals(root / "validation/good"))
    inputs, targets = map(
        np.stack, zip(*(example(tile, rng) for tile in tiles), strict=True)
    )
    truth = targets > 0.5
    results = {"regions": len(tiles), "prompt": dice(inputs[:, :, :, 3] > 0, truth)}
    for seed in ("42", "7", "13", "31"):
        model = SurfaceNet(4)
        model.load_state_dict(torch.load(folder / f"{seed}.pt", weights_only=True))
        model.eval()
        results[seed] = {}
        for mode in ("full", "no_color", "no_prompt"):
            batch = inputs.copy()
            if mode == "no_color":
                batch[:, :, :, :3] = 128
            if mode == "no_prompt":
                batch[:, :, :, 3] = 0
            raw = model(torch.from_numpy(batch)).sigmoid().numpy()
            prob = np.stack([cv.resize(im, (80, 80)) for im in raw])
            results[seed][mode] = {
                str(level): dice(prob > level, truth) for level in (0.25, 0.5, 0.75)
            }
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2])), allow_nan=False))
