"""Evaluate hidden-block predictions trained on the same five normal collections."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .dense_paste_check import images
from .distant_prediction import (
    Compatibility,
    Reliability,
    association,
    calibrate,
    evidence,
)
from .grid_context import SIZE, describe
from .role_vacancy_check import GROUPS


def collect(root):
    def normal(split):
        return np.stack([describe(im) for _, im in images(root, split + "/good")])

    train = normal("train")
    val = normal("validation")
    keys = []
    grids = []
    for group in GROUPS:
        for path, im in images(root, "test/" + group):
            keys.append(path)
            grids.append(describe(im))
    split = len(train) * 2 // 3
    return (
        evidence(train[:split], train[split:]),
        train,
        np.concatenate([val, np.stack(grids)]),
        len(val),
        keys,
        im.shape[:2],
    )


def check(root, batch, models, classifiers):
    _, train, query, n, paths, shape = batch
    actual = evidence(train, query)
    shuffled = evidence(train, query, shuffle=191)
    residuals = {"spatial": actual[..., 0], "linear": actual[..., 0] - actual[..., 1]}
    residuals["linear_shuffled"] = shuffled[..., 0] - shuffled[..., 1]
    for name, model in models.items():
        with torch.no_grad():
            mean, scale = model(actual)
            residuals[name + "_gain"] = actual[..., 0] - mean
            residuals[name + "_scale"] = residuals["linear"] / scale
        residuals[name] = model.residual(actual)
        residuals[name + "_shuffled"] = model.residual(shuffled)
    corr = association(batch[0])
    for name, model in classifiers.items():
        residuals[name + "_swap"] = model.score(actual, corr)
        residuals[name + "_broken"] = model.score(shuffled, corr)
    scores = {name: calibrate(r[:n], r[n:]) for name, r in residuals.items()}
    y, x = np.int32(
        (np.indices((SIZE, SIZE)) + 0.5) * np.array(shape)[:, None, None] / SIZE
    )
    records = {}
    for i, path in enumerate(paths):
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        maps = {}
        for name, (peaks, fields) in scores.items():
            field = fields[i]
            full = cv.resize(field, shape[::-1])
            peak = float(field.max())
            mask = full > max(peaks)
            proposal = full > peak * 0.5
            maps[name] = [
                peak,
                int(truth[y, x].flat[field.argmax()]),
                int((truth & mask).sum()),
                int(mask.sum()),
                int((truth & proposal).sum()),
                int(proposal.sum()),
            ]
        records[group + "/" + path.stem] = [int(truth.sum()), maps]
    return {"validation": {k: p for k, (p, _) in scores.items()}, "images": records}


def run(roots):
    if len(roots) < 2 or len({r.name for r in roots}) != len(roots):
        raise ValueError("Need distinct products for transfer")
    batches = [collect(root) for root in roots]
    result = {}
    for i, (root, batch) in enumerate(zip(roots, batches, strict=True)):
        training = [b[0] for j, b in enumerate(batches) if i != j]
        models = {str(seed): Reliability.fit(training, seed) for seed in (42, 7)}
        classifiers = {str(seed): Compatibility.fit(training, seed) for seed in (42, 7)}
        result[root.name] = check(root, batch, models, classifiers)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(parser.parse_args().roots), allow_nan=False, separators=(",", ":")
        )
    )
