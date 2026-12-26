"""Learn foreign material by moving, stretching and recoloring normal foreground."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .dim_repetition import moving
from .discontinuity import SurfaceNet
from .patch_balance_results import read
from .prompt_outline import bank
from .warning_cache import score, verified_masks


def paste(tile, crop, rng):
    n = len(crop)
    matrix = cv.getRotationMatrix2D(
        ((len(tile) - 1) / 2,) * 2, rng.uniform(0, 360), rng.uniform(0.7, 3.2)
    )
    matrix[:, 2] += (n - len(tile)) / 2 + rng.uniform(-n / 3, n / 3, 2)
    matrix[0] *= rng.uniform(0.6, 1.4)
    patch = cv.warpAffine(tile, matrix, (n, n))
    alpha = cv.GaussianBlur(
        patch[:, :, 3].astype("f") / 255, (7, 7), rng.uniform(0.4, 1.6)
    )
    material = patch[:, :, :3].astype("f") * rng.uniform(0.15, 1.15)
    material += rng.uniform(-25, 30) + rng.normal(0, 9, 3)
    image = crop + alpha[:, :, None] * (material.clip(0, 255) - crop)
    return image.astype(np.uint8), alpha


def learn(train, seed):
    tiles = bank(train)
    support = moving(train)
    if not tiles or support is None:
        raise ValueError("Missing mobile training examples")
    (x, y, w, h), area, _ = support

    def change(crop, rng):
        return paste(tiles[rng.integers(len(tiles))], crop, rng)

    with torch.random.fork_rng(devices=[]):
        net = SurfaceNet.learn(
            train[:, y : y + h, x : x + w], seed, damage=change, clean_every=3
        )
    return net, area


def proposals(net, area, image):
    scores = np.mean(
        [np.rot90(net.raw(np.rot90(image, i).copy()), -i) for i in range(4)], axis=0
    )
    values = cv.resize(scores, area.shape[::-1])
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(area & (values > 0)))
    for i in np.flatnonzero(stats[1:, 4] >= 16) + 1:
        x, y, w, h, _ = stats[i]
        window = np.s_[y : y + h, x : x + w]
        region = labels[window] == i
        z = values[window][region]
        yield window, region, np.array([z.sum(), z.mean(), z.max()])


def run(root, cache, seed):
    train, val = (
        load_normals(root / split / "good") for split in ("train", "validation")
    )
    net, area = learn(train, seed)
    limits = np.zeros(3)
    for image in val:
        for _, _, scores in proposals(net, area, image):
            limits = np.maximum(limits, scores)
    record = read(Path("normal_parts_trim_live.json.xz"))[str(seed)]
    changes = {}
    for key, image, old, truth in verified_masks(root, cache, str(seed), record):
        for window, part, scores in proposals(net, area, image):
            if scores[0] <= limits[0]:
                continue
            m = np.zeros_like(area)
            m[window] = part
            changes.setdefault(key, []).append(
                [scores.tolist(), score(m, truth), score(m & old, truth)]
            )
    return {"limits": limits.tolist(), "changes": changes}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    report = run(Path(sys.argv[2]), Path(sys.argv[3]), seed)
    with lzma.open(Path(sys.argv[4]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)
