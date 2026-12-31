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
        removed += int(missing([altered, partner], model.limit) == (0, i))
        shuffled += int(
            missing([altered, rng.permutation(partner)], model.limit) == (0, i)
        )
    return {
        "sites": len(groups),
        "correct": correct,
        "removed": removed,
        "shuffled": shuffled,
    }


def measure(root, seeds):
    data = paths.normal_data(root)
    models = [Attachment.fit(data, s) for s in seeds]
    if all(m is None for m in models):
        return [None] * len(seeds)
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
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    results = {42: {}, 7: {}}
    for root in args.roots:
        for seed, record in zip(results, measure(root, list(results)), strict=True):
            results[seed][root.name] = record
    print(json.dumps(results, allow_nan=False))
