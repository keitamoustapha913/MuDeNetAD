"""Diagnose local ranking versus competition from distant healthy texture."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from fine_context import FineContext, corrupt, tiles
from fine_ranking import ranking
from localization_metrics import load_mask
from normal_parts.data import read


def crop_box(mask, width, side=24):
    """Smallest centered window at least side tiles wide containing all positives."""
    if not mask.any():
        raise ValueError("Empty annotation")
    limits = []
    for coords, extent in zip(np.nonzero(mask), mask.shape, strict=True):
        a, b = coords.min() // width, coords.max() // width + 1
        n = (extent + width - 1) // width
        size = min(n, max(side, b - a))
        start = max(0, min(n - size, (a + b - size) // 2))
        limits.append(slice(start, start + size))
    return tuple(limits)


def compare(field, truth, width):
    result = []
    for side in [24, 48, max(field.shape)]:
        region = crop_box(truth, width, side)
        local = truth[tuple(slice(s.start * width, s.stop * width) for s in region)]
        result.append(ranking(field[region], local, width))
    return result


def summarize(rows):
    a = np.asarray(rows)
    return {
        "n": len(rows),
        "dice": a[:, :, 0].mean(0).tolist(),
        "hits": a[:, :, 1].sum(0).astype(int).tolist(),
    }


def check(root):
    def load(paths):
        return np.stack([tiles(read(p)) for p in paths])

    train = load(sorted((root / "train/good").glob("*.png")))
    valid = load(sorted((root / "validation/good").glob("*.png")))
    models = {seed: FineContext.fit(train, seed) for seed in [42, 7]}
    out = {seed: {} for seed in models}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(456)
        changed, mask = corrupt(torch.tensor(valid).permute(0, 3, 1, 2).float() / 255)
    synthetic = changed.permute(0, 2, 3, 1).mul(255).round().byte().numpy()
    paths = sorted((root / "test/structural_anomalies").glob("*.png"))
    shape = read(paths[0]).shape[:2]
    images = load(paths)
    truth = [load_mask(root, p.parent.name, p, shape) for p in paths]
    for seed, model in models.items():
        for label, batch, masks, width in [
            ("synthetic", synthetic, mask[:, 0].bool().numpy(), 1),
            ("structural_anomalies", images, truth, 3),
        ]:
            out[seed][label] = summarize(
                [
                    compare(f, t, width)
                    for f, t in zip(model.fields(batch), masks, strict=True)
                    if t.any()
                ]
            )
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
