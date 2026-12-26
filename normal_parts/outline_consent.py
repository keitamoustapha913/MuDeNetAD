"""Check whether two independent outlines support the same object."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .altered_parts import learn
from .data import load_normals
from .patch_balance_results import read
from .warning_cache import score, verified_masks


def values(net, image):
    return cv.resize(
        np.mean(
            [np.rot90(net.raw(np.rot90(image, i).copy()), -i) for i in range(4)], axis=0
        ),
        image.shape[1::-1],
    )


def agreements(field, prior, levels):
    if not prior.any():
        return
    size = prior.sum()
    for name, level in levels.items():
        _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(field > level))
        counts = np.bincount(labels[prior], minlength=len(stats))
        for index in np.flatnonzero(counts[1:]) + 1:
            shared = int(counts[index])
            total = int(size + int(stats[index, 4]) - shared)
            if total > size and 3 * shared >= total:
                yield name, shared, total, labels == index


def run(root, cache, seed, base=None):
    base = str(seed) if base is None else base
    train, val = (
        load_normals(root / split / "good") for split in ("train", "validation")
    )
    net, area, levels = fit(train, val, seed)
    record = read(Path("normal_parts_trim_live.json.xz"))[base]
    changes = {}
    for key, image, old, truth in verified_masks(root, cache, base, record):
        if not old.any():
            continue
        field = values(net, image)
        field[~area] = -np.inf
        for name, shared, total, part in agreements(field, old, levels):
            changes.setdefault(key, {}).setdefault(name, []).append(
                [shared, total, score(part | old, truth)]
            )
    return {"levels": levels, "changes": changes}


def fit(train, val, seed):
    net, area = learn(train, seed)
    sample = np.concatenate([values(net, im)[area] for im in val])
    levels = {
        "zero": 0.0,
        "rare": float(np.quantile(sample, 0.99)),
        "tail": float(np.quantile(sample, 0.995)),
    }
    return net, area, levels


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    report = run(Path(sys.argv[2]), Path(sys.argv[3]), seed, *sys.argv[5:])
    with lzma.open(Path(sys.argv[4]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)
