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
            score, point = peak(altered, model.context)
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


def edit(image, track, strength, rng):
    x, y, _ = track
    along = np.arange(image.shape[1]) - rng.choice(x[len(x) // 4 : 3 * len(x) // 4])
    mid = np.interp(np.arange(image.shape[1]), x, y)
    across = (
        np.arange(len(image))[:, None]
        - mid
        - rng.uniform(-1, 1)
        + along * rng.uniform(-0.12, 0.12)
    )
    truth = (abs(along) <= rng.integers(5, 12)) & (abs(across) <= rng.uniform(1, 2))
    alpha = strength * cv.GaussianBlur(truth.astype("f"), (3, 3), 0.65)[..., None]
    gray = image.mean(2, keepdims=True)
    return np.rint(image + (gray - image) * alpha).astype("B"), truth


def photo_controls(model, data, images):
    from dataclasses import replace

    normal = samples(data, "train", model.radius) + samples(
        data, "validation", model.radius
    )
    previous = replace(model, context=None, limit=max(peak(v)[0] for v in normal))
    result = {}
    for strength in (0.5, 0.8):
        rng = np.random.default_rng(2027)
        scores = []
        for im in images:
            view = np.rot90(im, model.turns)
            track = paths.discover(paths.student.crop(view), model.prior)
            if track is None:
                continue
            edited, truth = edit(view, track, strength, rng)
            pair = []
            for method in (previous, model):
                mask = method.propose(np.rot90(edited, -model.turns))
                if mask is None:
                    pair.append(0.0)
                    continue
                mask = np.rot90(mask, model.turns)
                pair.append(
                    200 * float((mask & truth).sum()) / (mask.sum() + truth.sum())
                )
            scores.append(pair)
        if scores:
            result[str(strength)] = {
                "cases": len(scores),
                "localized": np.count_nonzero(scores, axis=0).tolist(),
                "mean": np.mean(scores, axis=0).tolist(),
            }
    return result


def measure(root, seeds, *, learned=True):
    data = paths.normal_data(root)
    if data is None:
        return [None] * len(seeds)
    models = [Scratch.fit(data, seed, learned=learned) for seed in seeds]
    if models[0] is None:
        return [None] * len(seeds)
    reports = [
        {"limit": model.limit, "controls": controls(model, data), "proposals": {}}
        for model in models
    ]
    if learned:
        healthy = [paths.read(p) for p in sorted((root / "test/good").glob("*.png"))]
        for model, report in zip(models, reports, strict=True):
            report["photo_controls"] = photo_controls(model, data, healthy)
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
    parser.add_argument("--contrast-only", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    results = {42: {}, 7: {}}
    for root in args.roots:
        for seed, record in zip(
            results,
            measure(root, list(results), learned=not args.contrast_only),
            strict=True,
        ):
            results[seed][root.name] = record
    print(json.dumps(results, allow_nan=False))
