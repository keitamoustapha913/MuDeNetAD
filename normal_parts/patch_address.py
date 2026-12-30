"""Learn the support of normal patch colors jointly with their positions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from localization_metrics import load_mask

from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

COLORS = 22**3
GRID = 32


def codes(image):
    if max(image.shape[:2]) > GRID * 24:
        raise ValueError("Resize to the standard inspection grid first")
    b, g, r = cv.split(cv.blur(image, (7, 7))[::4, ::4].astype(np.int32) // 12)
    y, x = np.indices(b.shape, dtype=np.int32) // 6
    return b + 22 * g + 484 * r + COLORS * (x + GRID * y)


def coordinates(indices):
    cell, rgb = np.divmod(indices, COLORS)
    return np.column_stack(
        (rgb % 22, rgb // 22 % 22, rgb // 484, cell % GRID, cell // GRID)
    )


class PatchMemory:
    def __init__(self, examples, spatial=True):
        self.spatial = spatial
        self.cache = np.full(COLORS * (GRID**2 if spatial else 1), -1, np.float32)
        for example in examples:
            self.cache[self.index(example)] = 0
        known = np.flatnonzero(self.cache == 0)
        if not len(known):
            raise ValueError("Missing normal patches")
        self.tree = cKDTree(coordinates(known))

    def index(self, example):
        return example if self.spatial else example % COLORS

    def score(self, example):
        indices = self.index(example)
        unknown = np.unique(indices[self.cache[indices] < 0])
        if unknown.size:
            distances = self.tree.query(coordinates(unknown))[0]
            self.cache[unknown] = distances**2
        return cv.blur(self.cache[indices], (3, 3))


def outlines(scores, shape):
    # The sample at grid index i is centered on image pixel 4*i.
    y, x = np.indices(shape, dtype=np.float32) / 4
    field = cv.remap(scores, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    peak = field.max()
    return tuple(
        field > max(floor, peak * ratio) for floor, ratio in ((1.0, 0.3), (0.5, 0.12))
    )


def collect(root):
    train = [codes(read(p)) for p in sorted(root.glob("train/good/*.png"))]
    memories = {
        name: PatchMemory(train, name == "spatial") for name in ("color", "spatial")
    }
    del train
    valid = [codes(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    records = {
        name: {
            "limit": 1.5 * max(float(model.score(c).max()) for c in valid),
            "images": {},
        }
        for name, model in memories.items()
    }
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            example = codes(im)
            for name, model in memories.items():
                scores = model.score(example)
                peak = float(scores.max())
                if peak <= records[name]["limit"]:
                    continue
                masks = outlines(scores, im.shape[:2])
                truth = (
                    np.zeros_like(masks[0])
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                records[name]["images"][group + "/" + path.stem] = [
                    peak,
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in masks],
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
