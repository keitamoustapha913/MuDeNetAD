"""Test shared and held-out patch networks using all five product collections."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_transfer import metrics
from .shared_patch_transfer import Reference, describe, fit, maps, sample


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    if len(paths) < 192:
        raise ValueError("Need separate reference and network training images")

    def load(paths):
        return np.stack([describe(read(p)) for p in paths])

    ref = Reference.learn(load(paths[:96]))
    train = load(paths[96:192])
    return ref, sample(train, None), sample(train, ref)


def evaluate(root, ref, nets, seed):
    return evaluate_fields(root, lambda image: maps(describe(image), ref, nets), seed)


def evaluate_fields(root, predict, seed):
    limits = {}
    for p in sorted(root.glob("validation/good/*.png")):
        for name, value in predict(read(p)).items():
            limits[name] = max(limits.get(name, 0.0), float(value.max()))
    results = {name: [] for name in limits}
    truth = []
    labels = []
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        fields = predict(im)
        for name, value in fields.items():
            results[name].append(value - limits[name] / 2)
        label = path.parent.name
        labels.append(label)
        truth.append(
            np.zeros(im.shape[:2], bool)
            if label == "good"
            else load_mask(root, label, path, im.shape[:2])
        )
    for name, values in results.items():
        for group in ("logical", "structural", "combined"):
            ids = [
                j
                for j, label in enumerate(labels)
                if label == "good"
                or group == "combined"
                or label == group + "_anomalies"
            ]
            summary = metrics(
                [values[j] for j in ids], [truth[j] for j in ids], limits[name] / 2
            )
            yield f"{root.name} {seed} {name} {group} {summary}"


def run(roots, seeds=(42, 7)):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    refs, raw, relative = zip(*(collect(root) for root in roots), strict=True)
    for seed in seeds:
        common = {"raw_shared": fit(raw, seed), "shared": fit(relative, seed)}
        for i, root in enumerate(roots):
            nets = {
                **common,
                "raw_local": fit([raw[i]], seed),
                "local": fit([relative[i]], seed),
                "excluded": fit(relative, seed, omit=i),
            }
            yield from evaluate(root, refs[i], nets, seed)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
