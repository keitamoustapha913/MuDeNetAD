"""Measure region familiarity on two groups of saved neural proposals."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score
from spill_identity import Identity, proposal
from surface_transfer_masks import decode


def groups():
    rows = []
    for new, old in [(11, 42), (23, 7), (37, 13), (53, 29)]:
        a, b = map(
            json.loads, Path(f"spill_object_masks_{new}.txt").read_text().splitlines()
        )
        if a[1] != new or b[1] != old:
            raise ValueError("Different seeds")
        rows.append((b, a))
    return list(zip(*rows, strict=True))


def check(root, seed):
    model = Identity.fit(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model is None:
        return [root.name, seed, None]
    results = []
    for group in groups():
        if any(row[0] != root.name for row in group):
            raise ValueError("Different collection")
        hints = [row[2][-2] for row in group]
        rows = {}
        for key in sorted(set().union(*hints)):
            path = root / "test" / (key + ".png")
            im = read(path)
            shape = im.shape[:2]
            candidate = proposal(
                [decode(m[key], shape) if key in m else None for m in hints]
            )
            if candidate is None:
                continue
            region, core, agreement = candidate
            value = model.measure(im, region)
            stable = model.measure(im, core) if core.any() else None
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            rows[key] = [score(region, truth), agreement, value, stable]
        results.append([np.median([row[2][3] for row in group], axis=0).tolist(), rows])
    return [root.name, seed, [model.limits, results]]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1]), int(sys.argv[2])), allow_nan=False))
