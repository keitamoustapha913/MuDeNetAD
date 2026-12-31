"""Refit interface presence and compare changes with the original grid detector."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from divider_presence import Presence, contrastive, neighbors, strips
from localization_metrics import load_mask
from normal_parts import grid_fragment
from normal_parts import grid_instances as grid
from normal_parts import site_divider_context as context
from normal_parts.data import load_normals, read
from normal_parts.live_grid import shrink
from normal_parts.logical_scan_check import count
from normal_parts.scene_orientation import SceneOrientation


def original(image, axes, limit):
    small = shrink(image)
    gray = small.min(2)
    return np.array(
        [grid.strength(gray, w) < limit for w in grid.sections(small, axes)[1]]
    )


def evaluate(train, valid, root, seed):
    fitted = grid.fit(
        np.stack([shrink(i) for i in train]), np.stack([shrink(i) for i in valid]), seed
    )
    if fitted is None:
        return None
    cfg = fitted[1]
    axes = [np.asarray(a) for a in cfg["axes"]]
    limit = cfg["limits"][2]
    regions = list(strips(axes))
    model = Presence.fit(train, valid, axes, seed)
    if model is None:
        return {"active": False}

    def raw(images, r):
        return np.stack([context.raw_profiles(im, r) for im in images])

    positions = [neighbors(regions, train.shape[1:3], side) for side in (-1, 1)]
    ordered = contrastive(
        raw(train, regions), [raw(train, p) for p in positions], seed, ordered=True
    )
    orientation = SceneOrientation.fit(train)
    rows = {}
    for path in sorted(root.glob("test/*/*.png")):
        image, turn = orientation.align(read(path))
        field = context.raw_profiles(image, regions)
        flags = [original(image, axes, limit), ordered(field), model.missing(field)]
        if not any(x.any() for x in flags):
            continue
        mask = np.rot90(model.predict(image), -turn)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, mask.shape)
            if group != "good"
            else np.zeros_like(mask)
        )
        rows[group + "/" + path.stem] = [
            [np.flatnonzero(x).tolist() for x in flags],
            count(mask, truth),
        ]
    controls = {}
    for scale in (1.0, 0.75, 0.5):
        images = np.rint(valid * scale).astype("B")
        field = raw(images, regions)
        old = np.stack([original(im, axes, limit) for im in images])
        new = model.missing(field)
        # One artificial gap per healthy interface. Other interfaces stay intact.
        swapped = 0
        for positions_one_side in positions:
            donor = raw(images, positions_one_side)
            for j in range(len(regions)):
                views = field.copy()
                views[:, j] = donor[:, j]
                swapped += int(model.missing(views)[:, j].sum())
        controls[str(scale)] = [
            int(old.any(1).sum()),
            int(new.any(1).sum()),
            swapped,
            2 * len(images) * len(regions),
        ]
    return {"images": rows, "controls": controls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in args.roots:
        if grid_fragment.grid_loader(root, None, None) is None:
            print(root.name, "no grid", flush=True)
            continue
        train = load_normals(root / "train/good")
        valid = load_normals(root / "validation/good")
        for seed in (42, 7):
            print(
                root.name,
                seed,
                json.dumps(evaluate(train, valid, root, seed)),
                flush=True,
            )
        del train, valid
