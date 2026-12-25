"""Collect paired outlines without giving the model the edited coordinates."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .closed_edges import EdgeMemory, enclosing
from .data import read
from .logical_scan_check import count
from .outline_pairs import candidates, describe, paste
from .role_vacancy_check import GROUPS


def record(memory, image, truth):
    items = candidates(memory, image)
    counts = [count(mask, truth)[1:] for mask, _, _ in items]
    old = None
    if items:
        old = enclosing(items[0][0], [item[0] for item in items[1:]])
    return [
        int(truth.sum()),
        counts,
        describe(items).tolist(),
        count(old, truth)[1:] if old is not None else None,
    ]


def check(root):
    def paths(split):
        return sorted((root / split / "good").glob("*.png"))

    def normals(split):
        return (read(p) for p in paths(split))

    memory = EdgeMemory.learn(normals("train"), normals("validation"))
    report = {"limits": memory.limits.tolist()}
    for split, seed in (("train", 23), ("validation", 97)):
        rng = np.random.default_rng(seed)
        rows = {}
        for path in paths(split):
            example = paste(read(path), rng)
            if example is not None:
                rows[path.stem] = record(memory, *example)
        report[split] = rows
    rng = np.random.default_rng(167)
    report["stress"] = {}
    for path in paths("test"):
        example = paste(read(path), rng)
        if example is not None:
            report["stress"][path.stem] = record(memory, *example)
    real = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            real[group + "/" + path.stem] = record(memory, im, truth)
    report["images"] = real
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cv.setNumThreads(1)
    print(
        json.dumps(
            check(parser.parse_args().root), allow_nan=False, separators=(",", ":")
        )
    )
