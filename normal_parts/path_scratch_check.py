"""Audit narrow color losses and test against held-out simulated surface changes."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import path_palette as paths
from .path_scratch import Scratch, outline, peak, samples


def controls(model, data):
    validation = samples(data, "validation", model.radius)
    normal = samples(data, "train", model.radius)

    def raw(values):
        return peak(np.stack([values[0], values[0]]))[0]

    raw_limit = max(map(raw, normal + validation))
    report = {}
    for strength in (0.5, 0.8):
        rng = np.random.default_rng(2026)
        dice = []
        neural = direct = 0
        for v in validation:
            h, w = v[0].shape
            y, x = np.mgrid[:h, :w]
            along = y - rng.integers(2 * w, h - 2 * w)
            across = (
                x - rng.integers(w // 4, w - w // 4) + along * rng.uniform(-0.15, 0.15)
            )
            truth = (abs(along) <= rng.integers(4, 11)) & (
                abs(across) <= rng.uniform(0.8, 2)
            )
            loss = v[0] + strength * cv.GaussianBlur(truth.astype("f"), (3, 3), 0.65)
            altered = np.stack([loss, loss - np.median(loss, 1, keepdims=True)])
            score, point = peak(altered)
            mask = outline(model.net, altered, point)
            direct += int(raw(altered) > raw_limit)
            neural += int(
                score > model.limit and mask is not None and (mask & truth).any()
            )
            dice.append(
                0
                if mask is None
                else 200 * float((truth & mask).sum()) / (truth.sum() + mask.sum())
            )
        report[str(strength)] = {
            "cases": len(dice),
            "raw_alarms": direct,
            "localized": neural,
            "mean_outline": float(np.mean(dice)),
        }
    return report


def measure(root, seeds):
    data = paths.normal_data(root)
    if data is None:
        return [None] * len(seeds)
    models = [Scratch.fit(data, seed) for seed in seeds]
    if models[0] is None:
        return [None] * len(seeds)
    reports = [
        {"limit": model.limit, "controls": controls(model, data), "proposals": {}}
        for model in models
    ]
    for group in paths.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = paths.read(path)
            for model, report in zip(models, reports, strict=True):
                mask = model.propose(im)
                if mask is None:
                    continue
                truth = (
                    np.zeros_like(mask)
                    if group == "good"
                    else paths.load_mask(root, group, path, mask.shape)
                )
                report["proposals"][group + "/" + path.stem] = paths.count(mask, truth)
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
