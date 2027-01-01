"""Measure alignment and learned anomaly scores on repeated cells."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells import (
    collect,
    discover,
    fields,
    learn,
    reference,
    restore,
    vacancies,
)
from context_density import project, select
from context_region import RegionRule
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def evaluate(views, ref, net, shape):
    held = np.stack(list(fields(views[1][0], ref, net)))
    peak = float(held.max())
    level = float(np.quantile(held, 0.995))
    rule = RegionRule(held, False)
    masks = [{}, {}]
    for (i, cell, matrix), field in zip(
        views[2][1], fields(views[2][0], ref, net), strict=True
    ):
        for result, part in zip(
            masks, [select(field, peak, level), rule.predict(field)], strict=True
        ):
            if part.any():
                if i not in result:
                    result[i] = np.zeros(shape, bool)
                result[i] |= restore(shape, cell, matrix, part)
    return [peak, level, float(rule.limit)], masks


def annotations(root, paths):
    shape = read(paths[0]).shape[:2]
    return [
        load_mask(root, p.parent.name, p, shape)
        if p.parent.name != "good"
        else np.zeros(shape, bool)
        for p in paths
    ]


def measure(masks, truth, keys):
    return [
        {
            keys[i]: score(project(mask, truth[i].shape), truth[i])
            for i, mask in group.items()
            if mask.any()
        }
        for group in masks
    ]


def check(root, isolate=False):
    def photos(paths):
        return np.stack([read(p, 320) for p in paths])

    train = photos(sorted((root / "train/good").glob("*.png")))
    layout = discover(train)
    if layout is None:
        return None
    valid = photos(sorted((root / "validation/good").glob("*.png")))
    paths = sorted((root / "test").glob("*/*.png"))
    test = photos(paths)
    keys = [p.parent.name + "/" + p.stem for p in paths]
    truth = annotations(root, paths)
    results = {}
    for rotate in (True,) if isolate else (False, True):
        views = [collect(x, layout, rotate, isolate) for x in (train, valid, test)]
        ref = reference(views[0][0])
        for seed in (None, 42, 7):
            net = learn(views[0][0], ref, seed) if seed is not None else None
            limits, masks = evaluate(views, ref, net, train.shape[1:3])
            results[f"{int(rotate)}_{seed}"] = [limits, measure(masks, truth, keys)]
    expected = (len(layout[0][0]) - 1) * (len(layout[0][1]) - 1)
    if any(
        len(part[1]) != expected * len(ims)
        for part, ims in zip(views[:2], (train, valid), strict=True)
    ):
        raise ValueError("Normal occupancy is inconsistent")
    empty = vacancies(test, layout, views[2][1])
    return [
        root.name,
        [a.tolist() for a in layout[0]],
        layout[1],
        [len(x[0]) for x in views],
        {key: int(m.sum()) for key, m in zip(keys, truth, strict=True)},
        measure([empty], truth, keys)[0],
        results,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), "--isolate" in sys.argv[2:]), allow_nan=False
        )
    )
