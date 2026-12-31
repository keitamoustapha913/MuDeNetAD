"""Diagnostic only. Supply portions of real annotations to measure completion."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from completion_net import examples, proposals, train
from localization_metrics import load_mask
from normal_parts.data import read


def prompts(truth):
    y, x = np.nonzero(truth)
    if len(x) < 2:
        raise ValueError("Need at least two annotated pixels")
    distance = cv.distanceTransform(truth.astype("B"), cv.DIST_L2, 5)[y, x]
    # Break ties reproducibly without using color or predictions.
    order = np.random.default_rng(98).permutation(len(x))
    selected = order[np.argsort(-distance[order], kind="stable")[: len(x) // 2]]
    core = np.zeros_like(truth)
    core[y[selected], x[selected]] = True
    axis = x if np.ptp(x) >= np.ptp(y) else y
    first = np.argsort(axis, kind="stable")[: len(x) // 2]
    half = np.zeros_like(truth)
    half[y[first], x[first]] = True
    return {"core": core, "first": half, "last": truth & ~half, "intact": truth}


def measure(net, image, other, truth):
    out = {}
    for k, m in prompts(truth).items():
        masks = {
            "prior": m,
            **proposals(net, image, m),
            "unrelated": proposals(net, other, m)["half"],
        }
        scores = []
        for mask in masks.values():
            if (m & ~mask).any():
                raise ValueError("Lost prompt pixels")
            scores.append(
                200
                * np.count_nonzero(mask & truth)
                / (np.count_nonzero(mask) + np.count_nonzero(truth))
            )
        out[k] = scores
    return out


def evaluate(net, root):
    group = "structural_anomalies"
    refs = {
        key.split("/")[1]: int(n)
        for p, key, n, *_ in map(
            str.split, Path("paired_fresh_42.txt").read_text().splitlines()
        )
        if p == root.name and key.startswith(group + "/")
    }
    paths = sorted((root / "test" / group).glob("*.png"))
    held = sorted((root / "validation/good").glob("*.png"))
    if not refs or set(refs) != {p.stem for p in paths}:
        raise ValueError("Unpaired set")
    rows = []
    for i, path in enumerate(paths):
        image = read(path)
        other = read(held[i % len(held)])
        truth = load_mask(root, group, path, image.shape[:2])
        if truth.sum() != refs[path.stem] or other.shape != image.shape:
            raise ValueError("Different annotation or grid")
        rows.append(measure(net, image, other, truth))
    return {k: np.asarray([row[k] for row in rows]) for k in rows[0]}


def summary(rows):
    out = {}
    for k, scores in rows.items():
        delta = scores[:, 2] - scores[:, 0]
        out[k] = [
            scores.mean(0).round(5).tolist(),
            int((delta > 0).sum()),
            int((delta < 0).sum()),
            int((scores[:, 1] != scores[:, 0]).sum()),
        ]
    return out


def run(model, roots, seed):
    data = []
    for root in roots:
        rows = evaluate(model, root)
        data.append(rows)
        print(
            json.dumps(
                [seed, root.name, len(rows["core"]), summary(rows)], allow_nan=False
            ),
            flush=True,
        )
    total = {k: np.concatenate([r[k] for r in data]) for k in rows}
    if len(total["core"]) != 432:
        raise ValueError("Incomplete evaluation")
    print(json.dumps([seed, "all", 432, summary(total)], allow_nan=False), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    roots = list(map(Path, sys.argv[2:]))
    model = train(examples(roots, "train", seed, 64), seed)
    run(model, roots, seed)
