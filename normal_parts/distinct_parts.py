"""Calibrate duplicate detections from overlap of projected normal components."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .paired_detail import DetailInspector
from .paired_extent import adjust, lengths
from .rank_surplus import aligned
from .surplus_views import project
from .warning_cache import pack, paths, score


def overlap(masks):
    areas = masks.sum((1, 2))
    return max(
        int((a & b).sum()) / max(1, min(int(areas[i]), int(areas[j])))
        for i, a in enumerate(masks)
        for j, b in enumerate(masks[:i])
    )


def occupancy(model, im, row, *, pair=False):
    axis = model.axis
    if pair:
        views, grid = axis.rank.observe(im, row, axis.pose.radius, axis.bounds[0])
        sizes = lengths(axis.endpoint, views[None])[0]
    else:
        views, grid = aligned(axis, im, row)
        sizes = lengths(axis.endpoint, views[[0, 1, 2, 2]]).ravel()[:3]
    labels = abs(sizes[:, None] - axis.expected).argmin(1)
    coords = adjust(views, grid, sizes)
    masks = np.stack(
        [
            project(g, model.masks[k], im.shape[:2])
            for g, k in zip(coords, labels, strict=True)
        ]
    )
    return overlap(masks)


class DistinctParts:
    def __init__(self, inventory, val):
        self.original = inventory.surplus
        self.masks = self.original.masks
        self.limit = max(
            occupancy(
                self.original,
                im,
                np.column_stack(inventory.detector.locate(im)),
                pair=True,
            )
            for im in val
        )
        self.value = None

    def inspect(self, im, row):
        options, confidence = self.original.inspect(im, row)
        if "combined" in options:
            self.value = occupancy(self.original, im, row)
            if self.value > self.limit:
                options.pop("combined")
        return options, confidence


def run(root, cache, seed):
    val = load_normals(root / "validation/good")
    model = DetailInspector.learn(load_normals(root / "train/good"), val, seed)
    inventory = model.inventory.model
    guard = DistinctParts(inventory, val)
    rows = {}
    values = {}
    with lzma.open(cache / f"{seed}.bin.xz", "rb") as stream:
        for path in paths(root):
            im = read(path)
            key = path.parent.name + "/" + path.stem
            guard.value = None
            inventory.surplus = guard
            try:
                new = model.predict(im)
            finally:
                inventory.surplus = guard.original
            old = new
            if guard.value is not None:
                values[key] = guard.value
                if guard.value > guard.limit:
                    old = model.predict(im)
                    truth = (
                        load_mask(root, path.parent.name, path, old.shape)
                        if path.parent.name != "good"
                        else np.zeros_like(old)
                    )
                    rows[key] = [
                        score(old, truth),
                        score(new, truth),
                        pack(old ^ new).hex(),
                    ]
            raw = pack(old)
            if stream.read(len(raw)) != raw:
                raise ValueError(f"Different baseline on {path}")
        if stream.read(1):
            raise ValueError("Trailing masks")
    return rows, {"limit": guard.limit, "values": values}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    rows, evidence = run(Path(sys.argv[2]), Path(sys.argv[3]), seed)
    for name, obj in (("guard", rows), ("overlap", evidence)):
        with lzma.open(Path(sys.argv[4]) / f"{name}_{seed}.json.xz", "xt") as f:
            json.dump(obj, f, allow_nan=False)
