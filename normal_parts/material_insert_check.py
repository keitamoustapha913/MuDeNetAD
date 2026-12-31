"""Audit material-specific proposals and independent simulated inserts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .material_insert import Insert
from .role_vacancy_check import GROUPS


def controls(model, valid):
    rng = np.random.default_rng(2027)
    centers = np.argwhere(
        cv.erode(
            model.area.astype("B"),
            np.ones((71, 71), "B"),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
    )
    if not len(centers):
        return None
    result = {}
    for length in (40, 60):
        scores = []
        for im in valid:
            y, x = centers[rng.integers(len(centers))]
            angle = rng.uniform(0, np.pi)
            end = np.rint(length / 2 * np.array([np.cos(angle), np.sin(angle)])).astype(
                int
            )
            truth = np.zeros(model.area.shape, "B")
            cv.line(truth, tuple([x, y] - end), tuple([x, y] + end), 1, 3)
            alpha = cv.GaussianBlur(truth.astype("f"), (5, 5), 0.85)[..., None]
            color = np.percentile(im[model.area], 10, axis=0)
            edited = np.rint((1 - alpha) * im + alpha * color).astype("B")
            mask = model.propose(edited)
            scores.append(
                0
                if mask is None
                else float(200 * (mask & truth).sum() / (mask.sum() + truth.sum()))
            )
        result[str(length)] = [
            len(scores),
            int(np.count_nonzero(scores)),
            float(np.mean(scores)),
        ]
    return result


def measure(root, seeds):
    train, valid = [load_normals(root / g / "good") for g in ("train", "validation")]
    models = [Insert.fit(train, valid, seed) for seed in seeds]
    if models[0] is None:
        return [None] * len(seeds)
    reports = [
        {
            "channel": m.channel,
            "limit": m.limit,
            "controls": controls(m, valid),
            "proposals": {},
        }
        for m in models
    ]
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            for m, report in zip(models, reports, strict=True):
                mask = m.propose(im)
                if mask is None:
                    continue
                truth = (
                    np.zeros_like(mask)
                    if group == "good"
                    else load_mask(root, group, path, mask.shape)
                )
                report["proposals"][group + "/" + path.stem] = count(mask, truth)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    results = {42: {}, 7: {}}
    for root in args.roots:
        for seed, record in zip(results, measure(root, list(results)), strict=True):
            results[seed][root.name] = record
    print(json.dumps(results, allow_nan=False))
