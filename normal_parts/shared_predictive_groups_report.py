"""Compare hidden-cell prediction and standalone defect localization on five products."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.stats import rankdata

from localization_metrics import load_mask

from .data import read
from .shared_pigment_report import recount
from .shared_predictive_groups import (
    GROUPS,
    SIDE,
    Connected,
    Detector,
    Normal,
    describe,
    fit,
    links,
)
from .shared_texture_consistency_report import add


def controls(w, seed):
    xy = torch.cartesian_prod(torch.arange(SIDE), torch.arange(SIDE))
    near = (xy[:, None] - xy).abs().amax(-1) <= 1
    adjacent = near.float().fill_diagonal_(0)
    row, col = (xy // 4).T
    grid = torch.nn.functional.one_hot(row * 6 + col, GROUPS).float()
    order = torch.randperm(len(w), generator=torch.Generator().manual_seed(seed))
    return {
        "mean": torch.zeros_like(adjacent),
        "grid": links(grid),
        "neighbors": adjacent / adjacent.sum(1, keepdim=True),
        "shuffled": links(w[order]),
        "distant": links(w, near),
        "learned": links(w),
    }


def auc(scores, labels, target):
    selected = (labels == "good") | (labels == target)
    positive = labels[selected] == target
    n = positive.sum()
    return (
        100
        * (rankdata(scores[selected])[positive].sum() - n * (n + 1) / 2)
        / (n * (len(positive) - n))
    )


def report(root, seed, train, valid, test):
    normal = Normal.learn(train)
    x, y, z = map(normal.apply, (train, valid, test))
    w = fit(x, seed)
    results = {}
    rows = {}
    for name, m in controls(w, seed).items():
        detector = Detector.calibrate(x, y, m)
        scores = detector.scores(z)
        explained = float(100 * (1 - (y - m @ y).square().sum() / y.square().sum()))
        results[name] = detector, scores, explained
        if name in ("mean", "neighbors", "learned", "distant"):
            connected = Connected.calibrate(detector, x, y)
            results[name + "_area"] = connected, connected.scores(z), explained
    paths = sorted(root.glob("test/*/*.png"))
    labels = np.array([p.parent.name for p in paths])
    if len(paths) != len(z):
        raise ValueError("Prediction count differs from test set")
    for j, path in enumerate(paths):
        shape = read(path).shape[:2]
        label = path.parent.name
        truth = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, path, shape)
        )
        add(
            rows,
            label,
            truth,
            {
                name: det.mask(scores[j], shape)
                for name, (det, scores, _) in results.items()
            },
        )
    for name, (_, scores, explained) in results.items():
        peak = scores.amax(1).numpy()
        logical = auc(peak, labels, "logical_anomalies")
        structural = auc(peak, labels, "structural_anomalies")
        yield f"{seed} {root.name} {name} {explained:.3f} {logical:.3f} {structural:.3f} {recount(rows[name])}"


def run(seed, roots):
    for root in roots:

        def batch(paths):
            return torch.stack([describe(read(path)) for path in paths])

        yield from report(
            root,
            seed,
            batch(sorted(root.glob("train/good/*.png"))[:96]),
            batch(sorted(root.glob("validation/good/*.png"))),
            batch(sorted(root.glob("test/*/*.png"))),
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(int(sys.argv[1]), list(map(Path, sys.argv[2:]))):
        print(line, flush=True)
