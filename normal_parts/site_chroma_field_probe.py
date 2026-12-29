"""Probe cross-location patch copies and matched copies on healthy test photos."""

import argparse
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .site_chroma_field import ChromaField, fit_boundary


def transfers(image, donor, core, rng, *, radius=24):
    # Both trials replace the same square, with the same boundary geometry and donor photo.
    y, x = 4 * rng.choice(np.argwhere(core)) + 2
    radius = min(
        radius, int(y), int(x), image.shape[0] - int(y), image.shape[1] - int(x)
    )
    if radius < 1:
        raise ValueError("Invalid copy location")
    target = np.s_[y - radius : y + radius, x - radius : x + radius]
    mask = np.zeros(image.shape[:2], bool)
    mask[target] = True
    same = image.copy()
    same[target] = donor[target]
    other = image.copy()
    h, w = image.shape[:2]
    sy, sx = rng.integers([radius, radius], [h - radius + 1, w - radius + 1])
    other[target] = donor[sy - radius : sy + radius, sx - radius : sx + radius]
    return same, other, mask


def trial(models, photos, seed=123, *, radius=24):
    if len(photos) < 2:
        raise ValueError("Need distinct donor photos")
    rng = np.random.default_rng(seed)
    totals = np.zeros((len(models), 2, 3))
    for j, image in enumerate(photos):
        same, other, mask = transfers(
            image, photos[j - 1], models[0].core, rng, radius=radius
        )
        for i, model in enumerate(models):
            for k, edited in enumerate((same, other)):
                predicted = model.predict(edited, np.zeros_like(mask))
                hits = (predicted & mask).sum()
                totals[i, k] += [
                    predicted.any(),
                    hits > 0,
                    200 * hits / (mask.sum() + predicted.sum()),
                ]
    totals[:, :, 2] /= len(photos)
    return totals


def probe(root):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    direct = ChromaField.learn(train, validation, 42, learned=False)
    if direct is None:
        print(root.name, "abstain", flush=True)
        return
    models = [direct]
    for seed in (42, 7):
        net = fit_boundary(train, direct.mean, direct.scale, direct.core, seed)
        boundary = replace(direct, net=net)
        neural = replace(boundary)
        neural.calibrate_neural(train, validation)
        models.extend([boundary, neural])
    photos = [read(p) for p in sorted((root / "test/good").glob("*.png"))]
    rows = trial(models, photos)
    for name, row in zip(
        ("direct", "learned42", "neural42", "learned7", "neural7"), rows, strict=True
    ):
        print(root.name, len(photos), name, row.round(3).tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in parser.parse_args().roots:
        probe(root)
