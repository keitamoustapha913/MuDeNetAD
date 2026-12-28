"""Compare normal-only masked predictors on individual photographs."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import reciprocal as pair
from . import reciprocal_context as context
from .data import load_normals, read


def localization(model, errors, calibration, photos, groups, truth):
    # Attribute each alert to regions above their own healthy maximum.
    active = errors > calibration.max(0)
    active &= (errors.mean(1) > calibration.mean(1).max())[:, None]
    coarse = (active.astype("f") @ model.weights.numpy().T).reshape(photos.shape[:3])
    hits = predicted = actual = overlap = 0
    for i, group in enumerate(groups):
        if group == "structural_anomalies":
            continue
        mask = truth[i]
        pred = (
            cv.resize(coarse[i], mask.shape[::-1], interpolation=cv.INTER_LINEAR) > 0.5
        )
        hit = int((pred & mask).sum())
        hits += hit
        predicted += int(pred.sum())
        actual += int(mask.sum())
        overlap += int(hit > 0)
    return overlap, round(2 * hits / max(1, predicted + actual), 5)


def evaluate(train, val, test, groups, truth):
    grid = pair.downsample(train)
    held = np.arange(len(grid)) % 5 == 0
    candidate = pair.regions(grid[~held])
    if candidate is None:
        print("No pair")
        return
    parts, _ = candidate
    features = pair.describe(grid, parts)
    data = context.pixels(grid)
    validation = pair.downsample(val)
    photos = pair.downsample(test)
    for seed in (42, 7, 13):
        if not (pair.skill(features[~held], features[held], seed) > 0).all():
            print(seed, "no predictive pair")
            continue
        radius, w = context.extent(data, parts, seed)
        initial, base = context.extent(data, parts, seed, steps=0)
        print(seed, initial, radius, flush=True)
        for name, weights in [("initial", base), ("pair", w[:, :2]), ("context", w)]:
            model = context.fit(data, weights, seed)
            calibration = model.errors(validation)
            limit = calibration.mean(1).max()
            errors = model.errors(photos)
            scores = errors.mean(1)
            good, logical, damage = [
                scores[groups == g]
                for g in ("good", "logical_anomalies", "structural_anomalies")
            ]
            diff = logical[:, None] - good
            auc = (diff > 0).mean() + 0.5 * (diff == 0).mean()
            print(
                name,
                round(float(auc), 5),
                *[int((v > limit).sum()) for v in (good, logical, damage)],
                localization(model, errors, calibration, photos, groups, truth),
                flush=True,
            )


def run(root):
    paths = sorted(root.glob("test/*/*.png"))
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    test = [read(p) for p in paths]
    groups = np.array([p.parent.name for p in paths])
    truth = [
        load_mask(root, g, p, im.shape[:2])
        if g == "logical_anomalies"
        else np.zeros(im.shape[:2], bool)
        for g, p, im in zip(groups, paths, test, strict=True)
    ]
    evaluate(train, val, test, groups, truth)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for path in sys.argv[1:]:
        print(Path(path).name)
        run(Path(path))
