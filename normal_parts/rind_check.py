"""Refit normal context models and compare three ways of selecting a mismatch."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import rind as m
from .blemish import region
from .data import load_normals, read
from .rupture_check import PAIRS, save


def evaluate(root, channels, seed, rows, sub, mask, inputs):
    nets = m.fit(rows, PAIRS[seed], channels)
    images = {}
    cal = []
    for path, ft in inputs.items():
        opts = m.proposals(m.field(nets, ft), sub)
        values = [v for v, _ in opts] if opts else [0] * 3
        if path.parent.parent.name == "validation":
            cal.append(values)
            continue
        g = path.parent.name
        truth = (
            load_mask(root, g, path, mask.shape)
            if g != "good"
            else np.zeros(mask.shape, bool)
        )
        counts = []
        for _, comp in opts:
            counts.append([])
            for pad in (0, 4, 8):
                result = m.project(mask, comp, pad)
                counts[-1].append([int((truth & result).sum()), int(result.sum())])
        images[g + "/" + path.stem] = [int(truth.sum()), values, counts]
    return {"cal": cal, "images": images}


def run(root, folder):
    train = load_normals(root / "train/good")
    mask = region(train)
    if mask is None:
        return
    rows, sub = m.examples(train, mask)
    del train
    inputs = {
        p: m.features(read(p), mask)
        for p in sorted(
            list(root.glob("validation/good/*.png")) + list(root.glob("test/*/*.png"))
        )
    }
    for channels in [16, 8]:
        for seed in PAIRS:
            record = evaluate(root, channels, seed, rows, sub, mask, inputs)
            save(folder, root.name, seed, str(channels), record)
            print(channels, seed, np.max(record["cal"], 0), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(*map(Path, sys.argv[1:3]))
