"""Measure non-overlapping landmark compatibility on genuine and exchanged views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .set_context import SetContext, observe, select, stack


def match(pos):
    n, k, _ = pos.shape
    return np.stack(
        [np.stack([linear_sum_assignment(cdist(a, b))[1] for b in pos]) for a in pos]
    ).reshape(n, n, k)


@torch.no_grad()
def preference(model, samples, assignment):
    data = [(x - a) / b for x, (a, b) in zip(samples, model.stats, strict=True)]
    appearance, query = model.net(*data)
    n = len(query)
    other = appearance[np.arange(n)[None, :, None], assignment]
    differences = (query[:, None] * (appearance[:, None] - other)).sum(-1).numpy()
    paired = differences[~np.eye(n, dtype=bool)]
    return float((np.sign(paired).mean() + 1) / 2)


def auc(x, y):
    return float((rankdata(np.r_[x, y])[len(x) :].mean() - (len(y) + 1) / 2) / len(x))


def evaluate(root, seed, cache=None):
    if cache is None:
        detector = learn_landmarks(load_normals(root / "train/good"), seed, refine=True)
        radius = getattr(detector, "radius", 3)
    else:
        radius = float(cache["radius"])
    targets = []

    def samples(name, folder):
        data = []
        paths = sorted((root / folder).glob("*.png"))
        if cache is not None and len(cache[name]) != len(paths):
            raise ValueError("Different row count")
        for i, path in enumerate(paths):
            image = read(path)
            row = (
                cache[name][i]
                if cache is not None
                else np.column_stack(detector.locate(image))
            )
            data.append(observe(image, row, float(radius) * max(image.shape[:2]) / 96))
            if name == "logical_anomalies":
                truth = load_mask(root, name, path, image.shape[:2])
                x, y = np.int32(row[:-1, :2]).T
                targets.append(truth[y, x])
        return stack(data)

    train = samples("train", "train/good")
    val = samples("val", "validation/good")
    models = {
        mode: SetContext.learn(train, seed, mode)
        for mode in ("position", "peers", "scene", "all")
    }
    chosen = select(models, val)
    assignment = match(val[1].numpy())
    good = samples("good", "test/good")
    bad = samples("logical_anomalies", "test/logical_anomalies")
    hits = np.stack(targets)
    result = {}
    for mode, model in models.items():
        held = model.scores(val).numpy()
        clean = model.scores(good).numpy().max(1)
        scores = model.scores(bad).numpy()
        positive = scores.max(1)
        limit = held.max()
        picked = hits[np.arange(len(hits)), scores.argmax(1)]
        result[mode] = {
            "held_mean": float(held.mean()),
            "matched_preference": preference(model, val, assignment),
            "logical_auroc": auc(clean, positive),
            "alarms": int((clean > limit).sum()),
            "detected": int((positive > limit).sum()),
            "points": int(picked.sum()),
            "detected_points": int((picked & (positive > limit)).sum()),
        }
    return {
        "landmarks": hits.shape[1],
        "good": len(good[0]),
        "logical": len(hits),
        "validation": len(val[0]),
        "any_center": int(hits.any(1).sum()),
        "random_center": float(hits.mean(1).sum()),
        "chosen": chosen,
        "methods": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: evaluate(r, args.seed) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
