"""Combine independent whole-region matches with held-out neural patch predictions."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_patch_inventory as pi
from . import site_patch_match as pm
from . import site_transfer_residual as tr
from . import site_transfer_residual_check as rc
from .site_crop_identity import load_parts, predict


def fuse(collection, fields, truth, shape):
    group, _, val, (_, segments) = collection
    eligible = all(len(x) == group.count for x in val)
    alarms = predict(collection, None)[:, 0]
    outlines = tr.outlines(fields, len(val))[:, -1]
    result = []
    for alarm, ids, grid, target in zip(alarms, segments, outlines, truth, strict=True):
        base = (
            cv.resize(grid.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
        )
        extra = np.zeros_like(base)
        if alarm.any():
            extra = alarm[cv.resize(ids, shape[::-1], interpolation=cv.INTER_NEAREST)]
        union = base | extra
        masks = [
            base,
            extra,
            union,
            union if eligible else base,
            extra if eligible and extra.any() else base,
        ]
        result.append(
            [
                [
                    m.sum(),
                    0 if target is None else target.sum(),
                    0 if target is None else (m & target).sum(),
                ]
                for m in masks
            ]
        )
    return np.array(result)


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    data = {r: rc.data(r) for r in roots}
    collections = {r: load_parts(r) for r in roots}
    source = {}
    target = {}
    for r, (train, val, test, *_) in data.items():
        matches = pm.prep(train, val, test)
        counts = pi.make_counts(train, val, test)
        clean, _, masks = tr.training_edits(train)
        labels = torch.from_numpy(
            np.concatenate([np.zeros(clean.shape[:3], bool), masks])
        ).float()
        source[r] = (pi.inputs(matches[0], counts[0], 3), labels)
        target[r] = pi.inputs(matches[1], counts[1], 3)
    print("Patch, whole region, union, stable union, stable replacement")
    for seed in (42, 7):
        output = []
        labels = []
        for r in roots:
            groups = [source[q] for q in roots if q != r]
            fields = tr.score(tr.fit(groups, seed), target[r])
            rows = fuse(collections[r], fields, *data[r][-2:])
            categories = [p.parent.name for p in data[r][3]]
            print(seed, r.name, rc.metrics(rows, categories), flush=True)
            labels.extend(categories)
            output.append(rows)
        print(seed, "all", rc.metrics(np.concatenate(output), labels), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(parser.parse_args().roots)
