"""Compare transferred material localization on the five complete test sets."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_transfer import metrics
from .shared_patch_extent import Support, examples, fit
from .shared_patch_transfer import Reference, describe


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    if len(paths) < 288:
        raise ValueError("Need three sets of 96 healthy photos")

    def load(start):
        return np.stack([describe(read(path)) for path in paths[start : start + 96]])

    support = Support.learn(Reference.learn(load(0)), load(96))
    return support, examples(support, load(192))


def evaluate(root, support, models):
    def fields(im):
        x = support.features(describe(im))
        yield "ratio", np.expm1(x[:, :, 10])
        for name, predict in models.items():
            yield name, predict(x)

    yield from evaluate_maps(root, ["ratio", *models], fields, {"ratio"})


def evaluate_maps(root, names, fields, distances):
    maxima = dict.fromkeys(names, 0.0)
    for path in sorted(root.glob("validation/good/*.png")):
        for name, field in fields(read(path)):
            maxima[name] = max(maxima[name], float(field.max()))
    results = {name: [] for name in names}
    truth = []
    labels = []
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        for name, field in fields(im):
            results[name].append(
                field - maxima[name] / 2 if name in distances else field
            )
        label = path.parent.name
        labels.append(label)
        truth.append(
            np.zeros(im.shape[:2], bool)
            if label == "good"
            else load_mask(root, label, path, im.shape[:2])
        )
    for name in names:
        limit = maxima[name] / 2 if name in distances else maxima[name]
        for group in ("logical", "structural", "combined"):
            ids = [
                j
                for j, label in enumerate(labels)
                if label == "good"
                or group == "combined"
                or label == group + "_anomalies"
            ]
            summary = metrics(
                [results[name][j] for j in ids], [truth[j] for j in ids], limit
            )
            yield f"{root.name} {name} {group} {summary}"


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    refs, groups = zip(*(collect(root) for root in roots), strict=True)
    shared = {f"shared_{s}": fit(groups, s) for s in (42, 7)}
    for i, root in enumerate(roots):
        other = groups[:i] + groups[i + 1 :]
        excluded = {f"excluded_{s}": fit(other, s) for s in (42, 7)}
        yield from evaluate(root, refs[i], {**shared, **excluded})


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
