"""Measure agreement with unaltered separator decisions under exposure changes."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from divider_presence import contrastive, neighbors, normalized, strips
from divider_presence_check import original
from normal_parts import grid_instances as grid
from normal_parts import site_divider_context as context
from normal_parts.data import load_normals, read
from normal_parts.live_grid import shrink


def relative(raw):
    return normalized(raw, raw).max(-1).mean(-1)


def changes(reference, predicted):
    return {
        "changed_views": int(np.any(reference != predicted, axis=1).sum()),
        "lost_interfaces": int((reference & ~predicted).sum()),
        "added_interfaces": int((~reference & predicted).sum()),
    }


def run(root):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    small = np.stack([shrink(im) for im in train])
    axes = grid.lattice(small.mean(0), 15, 20)
    if axes is None:
        return None
    limit = 0.75 * min(
        grid.strength(im.min(2), w)
        for im in [*small, *map(shrink, valid)]
        for w in grid.sections(im, axes)[1]
    )
    regions = list(strips(axes))

    def raw(images, r):
        return np.stack([context.raw_profiles(im, r) for im in images])

    real = raw(train, regions)
    negative = [
        raw(train, neighbors(regions, train.shape[1:3], side)) for side in (-1, 1)
    ]
    detectors = {str(s): contrastive(real, negative, s) for s in (42, 7)}
    threshold = min(relative(real).min(), relative(raw(valid, regions)).min())
    test = np.stack([read(p) for p in sorted(root.glob("test/*/*.png"))])
    old = np.stack([original(im, axes, limit) for im in test])
    scores = {}
    for scale in [1.0, 0.75, 0.5]:
        images = np.rint(test * scale).astype("B")
        inputs = raw(images, regions)
        decisions = {
            "absolute": np.stack([original(im, axes, limit) for im in images]),
            "relative": relative(inputs) < 0.75 * threshold,
            **{s: detect(inputs) for s, detect in detectors.items()},
        }
        scores[str(scale)] = {name: changes(old, m) for name, m in decisions.items()}
    return {"photos": len(old), "interfaces": int(old.sum()), "scores": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root)))
