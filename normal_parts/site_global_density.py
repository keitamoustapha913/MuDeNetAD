"""Estimate local texture likelihood on every product without supplied regions."""

import cv2 as cv
import numpy as np
import torch

from . import site_item_density as density


def grid(image):
    return density.descriptors(image)[2::4, 2::4].copy()


@torch.no_grad()
def cost(model, data):
    flow, mean, scale = model
    x = (torch.from_numpy(data) - mean) / scale
    return flow(x).numpy()


def train_bank(images):
    return np.stack([grid(im) for im in images[::12]])


def evaluate(images, model):
    for image in images:
        yield cost(model, grid(image))


def smoothed(raw):
    return cv.blur(raw, (3, 3))


def moments(field):
    return cv.blur(np.stack([field, field * field], -1), (9, 9))


def standardized(field, stats):
    mu, second = cv.split(stats)
    scale = np.sqrt(np.maximum(second - mu * mu, 0))
    return (field - mu) / (scale + max(float(np.median(scale)), 0.05))


def calibrate(raw):
    """Each validation photo is scored against only its peers."""
    if len(raw) < 2:
        raise ValueError("Need at least two healthy reference images")
    fields = np.stack([smoothed(x) for x in raw])
    stats = np.stack([moments(x) for x in fields])
    total = stats.sum(0, dtype=np.float64)
    local = max(
        standardized(x, (total - m) / (len(raw) - 1)).max()
        for x, m in zip(fields, stats, strict=True)
    )
    return total / len(raw), np.array([fields.max(), local])


def responses(raw, reference):
    field = smoothed(raw)
    return field, standardized(field, reference)


def mask(score, limit, shape):
    return (
        cv.resize(
            (score > limit).astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
        )
        > 0
    )


def inspect(root, seed):
    from localization_metrics import load_mask

    from .data import read

    train = sorted((root / "train/good").glob("*.png"))
    val = sorted((root / "validation/good").glob("*.png"))
    bank = np.stack([grid(read(p)) for p in train[::12]])
    model = density.fit(bank, seed)
    reference, limits = calibrate(list(evaluate(map(read, val), model)))
    for path in sorted(root.glob("test/*/*.png")):
        if path.parent.name == "logical_anomalies":
            continue
        image = read(path)
        fields = responses(cost(model, grid(image)), reference)
        masks = [
            mask(z, t, image.shape[:2]) for z, t in zip(fields, limits, strict=True)
        ]
        healthy = path.parent.name == "good"
        truth = (
            np.zeros(image.shape[:2], bool)
            if healthy
            else load_mask(root, path.parent.name, path, image.shape[:2])
        )
        yield [
            (healthy, False, int(out.sum()), int(truth.sum()), int((out & truth).sum()))
            for out in masks
        ]


def benchmark(roots, seeds):
    if len({root.resolve() for root in roots}) != 5 or len(roots) != 5:
        raise ValueError("Expected five different collections")
    for seed in seeds:
        combined = []
        for root in roots:
            rows = list(inspect(root, seed))
            combined.extend(rows)
            print(seed, root.name, report(rows), flush=True)
        print(seed, "combined", report(combined), flush=True)


def report(rows):
    from .site_set_route import breakdown

    result = {}
    for name, group in zip(("global", "spatial"), zip(*rows, strict=True), strict=True):
        result[name] = breakdown(group)["structural"]
        result[name]["healthy_alarms"] = sum(
            bool(p) for good, _, p, _, _ in group if good
        )
    return result


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    options = parser.parse_args()
    cv.setNumThreads(1)
    benchmark(options.roots, options.seeds)
