"""Replay fallback on every empty group and verify the full proposal inventory."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals
from .data import read as image
from .shape_alarm import ShapeAlarm
from .shift_empty_results import GROUPS, apply, compare, estimate, read, recount
from .split_progress import progress
from .warning_cache import paths, score


def collect(root, seed):
    model = ShapeAlarm.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    data = {}
    for path in paths(root):
        im = image(path)
        key = path.parent.name + "/" + path.stem
        proposals = list(model.proposals(im))
        mask = np.zeros(im.shape[:2], bool)
        for _, part in proposals:
            mask |= part
        truth = (
            load_mask(root, path.parent.name, path, mask.shape)
            if path.parent.name != "good"
            else np.zeros_like(mask)
        )
        data[key] = [score(mask, truth), [name for name, _ in proposals]]
    return {
        "images": data,
        "limits": model.limits.tolist(),
        "contrast": model.interior.limit if model.interior else None,
    }


def restore(ref, branches, previous, data):
    if data.keys() != ref.keys():
        raise ValueError("Missing test predictions")
    edits = previous.copy()
    for k, (counts, names) in data.items():
        t, h, p = counts
        if t != sum(ref[k][2]) or not 0 <= h <= min(p, t):
            raise ValueError("Invalid proposal counts")
        if not p:
            continue
        rows = (
            recount(ref[k], branches[k], GROUPS, None)
            if k in branches
            else estimate(ref[k], GROUPS)
        )
        for ids, c in previous.get(k, []):
            rows[ids] = c
        selected = np.flatnonzero(rows[:, 2] == 0)
        print(k, names, counts, len(selected))
        if not len(selected):
            continue
        exclude = set(selected)
        edits[k] = [[selected.tolist(), counts]] + [
            [sorted(set(ids) - exclude), c]
            for ids, c in previous.get(k, [])
            if set(ids) - exclude
        ]
    return edits


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    path = Path(f"normal_parts_shape_alarm_{seed}.json.xz")
    if len(sys.argv) > 2:
        result = collect(Path(sys.argv[2]), seed)
        with lzma.open(path, "xt") as f:
            json.dump(result, f)
    ref, branches, shift, previous = [
        read(Path(f"normal_parts_{f}.json.xz"))
        for f in ("twelve_votes", "branch_votes", "shift_probe", f"gloss_guard_{seed}")
    ]
    previous = apply(ref, branches, previous["edits"], shift)
    changes = restore(ref, branches, previous, read(path)["images"])
    compare(ref, branches, previous, changes)
    progress(Path("."), changes, trimmed=True)
