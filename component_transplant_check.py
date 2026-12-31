"""Refit foreign-object segmentation on healthy data, measure proposals separately."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from component_transplant import cutouts, fields, fit, layout, outline, peak
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.live_grid import shrink
from normal_parts.logical_scan_check import count
from normal_parts.role_vacancy_check import GROUPS
from normal_parts.scene_orientation import SceneOrientation
from recurring_axes import discover


def sources(roots, seed):
    objects = []
    targets = []
    for root in roots:
        train = load_normals(root / "train/good")
        valid = load_normals(root / "validation/good")
        small = np.stack([shrink(im) for im in train])
        axes = discover(small, np.stack([shrink(im) for im in valid]), seed)
        if axes is not None:
            objects.extend(cutouts(train[:20]))
        elif layout(train) is not None:
            targets.append(root)
        del train, valid, small
    return objects, targets


def evaluate(root, bank, seed):
    train = load_normals(root / "train/good")
    orient = SceneOrientation.fit(train)
    labels = layout(train)
    small = np.stack([shrink(im) for im in train])
    del train
    valid = np.stack([shrink(im) for im in load_normals(root / "validation/good")])
    model = fit(small, labels, bank, seed)
    limits = [
        max(peak(field, labels)[0] for field in fields(model, group))
        for group in (small, valid)
    ]
    records = {}
    totals = {}
    for group in GROUPS:
        files = sorted((root / "test" / group).glob("*.png"))
        totals[group] = len(files)
        views = [orient.align(read(p)) for p in files]
        batch = np.stack([shrink(im) for im, _ in views])
        for path, (image, turn), field in zip(
            files, views, fields(model, batch), strict=True
        ):
            score, point = peak(field, labels)
            if score <= max(0, *limits):
                continue
            mask = np.rot90(outline(field, point, image.shape[:2]), -turn)
            truth = (
                load_mask(root, group, path, mask.shape)
                if group != "good"
                else np.zeros_like(mask)
            )
            records[group + "/" + path.stem] = [score, count(mask, truth)]
    return {"limits": limits, "totals": totals, "records": records}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    paths = list(map(Path, sys.argv[1:]))
    for seed in [42, 7]:
        bank, targets = sources(paths, seed)
        print(seed, len(bank), [t.name for t in targets], flush=True)
        if not bank:
            continue
        for t in targets:
            print(seed, t.name, json.dumps(evaluate(t, bank, seed)), flush=True)
