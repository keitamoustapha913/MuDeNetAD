"""Measure the effect of adding disjoint good training images to calibration."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_density import fit, maps, project, select
from context_density_check import views
from context_region import RegionRule
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def split(paths):
    return [p for i, p in enumerate(paths) if i % 5], [
        p for i, p in enumerate(paths) if not i % 5
    ]


def check(root):
    train_paths, extra_paths = split(sorted((root / "train/good").glob("*.png")))
    train = views(train_paths)
    valid = views(sorted((root / "validation/good").glob("*.png")))
    extra = views(extra_paths)
    paths = sorted((root / "test").glob("*/*.png"))
    test = views(paths)
    shape = read(paths[0]).shape[:2]
    truth = [
        load_mask(root, p.parent.name, p, shape)
        if p.parent.name != "good"
        else np.zeros(shape, bool)
        for p in paths
    ]
    keys = [p.parent.name + "/" + p.stem for p in paths]
    results = {}
    for seed in (42, 7):
        model = fit(train, seed, False)
        held = np.stack(list(maps(model, valid)))
        extended = np.concatenate([held, np.stack(list(maps(model, extra)))])
        observations = list(maps(model, test))
        for mode, cal in [("valid", held), ("extended", extended)]:
            peak, level = float(cal.max()), float(np.quantile(cal, 0.995))
            rule = RegionRule(cal, False)
            rows = [{}, {}]
            for key, field, mask in zip(keys, observations, truth, strict=True):
                for dest, part in zip(
                    rows, [select(field, peak, level), rule.predict(field)], strict=True
                ):
                    if part.any():
                        dest[key] = score(project(part, shape), mask)
            results[f"{seed}_{mode}"] = [peak, level, float(rule.limit), rows]
    return [
        root.name,
        [len(train), len(valid), len(extra)],
        {key: int(m.sum()) for key, m in zip(keys, truth, strict=True)},
        results,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
