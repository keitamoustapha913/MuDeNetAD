"""Diagnostic only. Measure ranking before healthy calibration or region growth."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from fine_context import FineContext, corrupt, tiles
from localization_metrics import load_mask
from normal_parts.data import read


def ranking(field, truth, width=3):
    h, w = truth.shape
    if (
        field.shape != ((h + width - 1) // width, (w + width - 1) // width)
        or not truth.any()
    ):
        raise ValueError("Expected aligned scores and nonempty truth")
    hits = (
        np.pad(truth, ((0, -h % width), (0, -w % width)))
        .reshape(field.shape[0], width, field.shape[1], width)
        .sum((1, 3))
    )
    area = np.minimum(width, h - np.arange(0, h, width))[:, None] * np.minimum(
        width, w - np.arange(0, w, width)
    )
    order = np.argsort(-field.ravel(), kind="stable")
    values = field.ravel()[order]
    last = np.r_[values[:-1] != values[1:], True]
    dice = (
        200 * hits.ravel()[order].cumsum() / (hits.sum() + area.ravel()[order].cumsum())
    )
    return float(dice[last].max()), int(hits.ravel()[order[0]] > 0)


def summarize(rows):
    return {
        "n": len(rows),
        "best_mean": float(np.mean([x for x, _ in rows])),
        "peak_hits": sum(y for _, y in rows),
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
    for seed, model in models.items():
        out[seed]["synthetic"] = summarize(
            [
                ranking(f, t, 1)
                for f, t in zip(
                    model.fields(synthetic), mask[:, 0].bool().numpy(), strict=True
                )
                if t.any()
            ]
        )
    for group in ["logical_anomalies", "structural_anomalies"]:
        paths = sorted((root / "test" / group).glob("*.png"))
        images = load(paths)
        shape = read(paths[0]).shape[:2]
        fields = {seed: model.fields(images) for seed, model in models.items()}
        rows = {seed: [] for seed in models}
        for i, path in enumerate(paths):
            truth = load_mask(root, group, path, shape)
            for seed in models:
                rows[seed].append(ranking(fields[seed][i], truth))
        for seed in models:
            out[seed][group] = summarize(rows[seed])
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
