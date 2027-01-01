"""Test whether global channel shifts explain anomalous regions on healthy photos."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_density import fit, maps, observe, project, select
from context_region import RegionRule
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def adjust(image):
    mean, std = cv.meanStdDev(image)
    return (image.astype("f") - mean.reshape(3).astype("f")) / np.maximum(
        std.reshape(3).astype("f"), 1
    ) * 40 + 100


def check(root):
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    truth = [
        load_mask(root, p.parent.name, p, shape)
        if p.parent.name != "good"
        else np.zeros(shape, bool)
        for p in paths
    ]

    def collect(files):
        values = []
        summary = []
        for path in files:
            image = read(path)
            mean, std = cv.meanStdDev(image)
            summary.append(np.r_[mean.ravel(), std.ravel()])
            values.append(observe(adjust(image)))
        return torch.stack(values), np.stack(summary)

    train, a = collect(sorted((root / "train/good").glob("*.png")))
    valid, b = collect(sorted((root / "validation/good").glob("*.png")))
    test, c = collect(paths)
    keys = [p.parent.name + "/" + p.stem for p in paths]
    normal = c[[key.startswith("good/") for key in keys]]
    stats = [[x.mean(0).tolist(), x.std(0).tolist()] for x in (a, b, normal)]
    results = {}
    for seed in (42, 7):
        model = fit(train, seed, False)
        held = np.stack(list(maps(model, valid)))
        peak, level = float(held.max()), float(np.quantile(held, 0.995))
        rule = RegionRule(held, False)
        rows = [{}, {}]
        for key, field, mask in zip(keys, maps(model, test), truth, strict=True):
            for dest, part in zip(
                rows, [select(field, peak, level), rule.predict(field)], strict=True
            ):
                if part.any():
                    dest[key] = score(project(part, shape), mask)
        results[str(seed)] = rows
    return [
        root.name,
        stats,
        {key: int(m.sum()) for key, m in zip(keys, truth, strict=True)},
        results,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
