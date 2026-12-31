"""Audit interior site prediction and simulated attachment removal."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import path_palette as paths
from .attachment import Attachment, examples, missing, training


def controls(model, data):
    samples = examples(data[1]["validation"], data[3]["validation"], model.width)
    groups = training(samples, model.pitch)
    correct = removed = shuffled = 0
    rng = np.random.default_rng(2026)
    for k, (patches, i, _) in enumerate(groups):
        scores = model.scores(patches)
        correct += int(scores.argmax() == i)
        altered = scores.copy()
        altered[i] = scores[(i + 1) % len(scores)]
        partner = model.scores(groups[k ^ 1][0])

        pair = [altered, partner] if k % 2 == 0 else [partner, altered]
        removed += int(missing(pair, model.limit, model.partners) == (k % 2, i))
        pair[1 - k % 2] = rng.permutation(partner)
        shuffled += int(missing(pair, model.limit, model.partners) == (k % 2, i))
    return {
        "sites": len(groups),
        "correct": correct,
        "removed": removed,
        "shuffled": shuffled,
    }


def geometry(model, data):
    from .attachment_trace import curves, segments

    if model.trace is None:
        return None
    images = data[1]["validation"]
    labels = data[3]["validation"]
    samples = examples(images, labels, model.width)
    groups = training(samples, model.pitch)
    observations = curves(samples, groups, labels, images[0].shape[1], model.pitch)
    values = segments(observations, model.width)
    if not len(values):
        return None

    def error(shape):
        return float(np.abs(values - values[:, [-1]] * shape).mean())

    return {
        "sections": len(values),
        "constant": error(0),
        "linear": error(np.linspace(0, 1, values.shape[1])),
        "learned": error(model.trace.shape),
    }


def measure(root, seeds, *, geometry_only=False, window_only=False):
    data = paths.normal_data(root)
    models = [Attachment.fit(data, s) for s in seeds]
    if all(m is None for m in models):
        return [None] * len(seeds)
    if geometry_only:
        return [geometry(model, data) for model in models]
    if window_only:
        for model in models:
            model.trace = None
    reports = [
        {
            "window": m.window,
            "pitch": m.pitch,
            "limit": m.limit,
            "controls": controls(m, data),
            "proposals": {},
        }
        for m in models
    ]
    for group in paths.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = paths.read(path)
            for m, report in zip(models, reports, strict=True):
                mask = m.propose(im)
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--geometry-only", action="store_true")
    mode.add_argument("--window-only", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    results = {42: {}, 7: {}}
    for root in args.roots:
        for seed, record in zip(
            results,
            measure(
                root,
                list(results),
                geometry_only=args.geometry_only,
                window_only=args.window_only,
            ),
            strict=True,
        ):
            results[seed][root.name] = record
    print(json.dumps(results, allow_nan=False))
