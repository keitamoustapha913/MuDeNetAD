"""Evaluate stable occupancy only where healthy center assignments are stationary."""

import argparse
from itertools import chain
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_persistent_detail as detail
from .data import read
from .peak_set import discover
from .site_set import Occupancy, partition
from .site_stable_mass import StableMass, histogram
from .site_visible_inventory import VisibleInventory, positions


def check(root, *, details=False, neural=False, rotate=False):
    def orient(image):
        return np.ascontiguousarray(np.rot90(image)) if rotate else image

    def frame(path):
        return orient(read(path))

    paths = sorted(root.glob("train/good/*.png"))
    pop = discover([frame(path) for path in paths[::12]])
    if pop.separation <= 1:
        print(root.name, "no separated population", flush=True)
        return
    train = np.stack([frame(path) for path in paths])
    centers = positions(
        train, (frame(p) for p in sorted(root.glob("validation/good/*.png"))), pop
    )
    if centers is None:
        print(root.name, "mobile", flush=True)
        return
    print(root.name, "sites", len(centers), "rotated", rotate, flush=True)
    labels, outside = partition(train.shape[1:3], centers)
    samples = np.stack([histogram(im, labels) for im in train])
    background = histogram(np.median(train[::8], axis=0).astype("B"), labels)
    models = {}
    for seed in (42, 7):
        if not (details or neural):
            models[seed, "prior"] = Occupancy.learn(train, centers, seed)
        for label in ("both",) if details or neural else ("stable", "suppress", "both"):
            models[seed, label] = StableMass.from_counts(
                labels,
                outside,
                samples,
                background,
                seed,
                stable=label != "suppress",
                suppress=label != "stable",
            )
    records = {k: [] for k in models}
    neural_models = {}
    if neural:
        ref, frames = detail.Reference.learn(train)
        for seed in (42, 7):
            neural_models[seed] = detail.NeuralDetail.learn(ref, frames, seed)
            records[seed, "neural"] = []
            records[seed, "unexplained"] = []
        detail.calibrate_neural(
            list(neural_models.values()),
            chain(
                train, (frame(p) for p in sorted(root.glob("validation/good/*.png")))
            ),
        )
        print(
            "neural limits",
            [(m.cutoff, m.limit) for m in neural_models.values()],
            flush=True,
        )
    checks = {}
    if details:
        ref, frames = detail.Reference.learn(train)
        for seed in (42, 7):
            records[seed, "growth"] = []
            records[seed, "margin"] = []
            for mode in ("direct", "signed", "paired"):
                checks[seed, mode] = detail.Detail.learn(ref, frames, seed, mode)
                records[seed, mode] = []
        detail.calibrate(
            list(checks.values()),
            (frame(p) for p in sorted(root.glob("validation/good/*.png"))),
        )
        print("limits", {key: m.limit for key, m in checks.items()}, flush=True)
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        image, truth = orient(image), orient(truth)
        masks = {}
        for key, model in models.items():
            mask = model.predict(image)
            if key[1] == "prior":
                mask = mask[-1]
            masks[key] = mask
        if neural_models:
            if any(not mask.any() for mask in masks.values()):
                aligned, mat = ref.align(image)
                valid = detail.supported(aligned.shape, mat)
                features = ref.features(aligned)
            for seed, model in neural_models.items():
                prior = masks[seed, "both"]
                masks[seed, "neural"] = (
                    prior
                    if prior.any()
                    else model.outline(model.scores(features, valid), mat)
                )
                combined = VisibleInventory(models[seed, "both"], model)
                masks[seed, "unexplained"] = (
                    prior
                    if prior.any()
                    else combined.filter_detail(image, masks[seed, "neural"])
                )
        if checks:
            if any(not mask.any() for mask in masks.values()):
                aligned, mat = ref.align(image)
                features = ref.features(aligned)
            for seed in (42, 7):
                prior = masks[seed, "both"]
                if prior.any():
                    for mode in ("direct", "signed", "paired", "growth", "margin"):
                        masks[seed, mode] = prior
                    continue
                components = {}
                for mode in ("direct", "signed", "paired"):
                    model = checks[seed, mode]
                    components[mode] = model.components(features)
                    masks[seed, mode] = detail.project(
                        components[mode], mat, model.limit
                    )
                limit = checks[seed, "direct"].limit
                masks[seed, "margin"] = detail.project(
                    components["direct"], mat, limit, margin=2
                )
                masks[seed, "growth"] = detail.project(
                    components["direct"], mat, limit, extension=components["paired"]
                )
        for key, mask in masks.items():
            records[key].append(
                (
                    group == "good",
                    group == "logical_anomalies",
                    mask.sum(),
                    truth.sum(),
                    (mask & truth).sum(),
                )
            )
    for key, rows in records.items():
        g, l, a, b, t = np.array(rows).T
        healthy, logical = g > 0, l > 0
        print(
            root.name,
            key,
            "healthy",
            sum(a[healthy] > 0),
            "structural",
            sum(a[~(healthy | logical)] > 0),
            "hits",
            sum(t[logical] > 0),
            "mean",
            np.mean(200 * t[logical] / (a + b)[logical]),
            "pooled",
            200 * t[logical].sum() / (a + b)[logical | healthy].sum(),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--details", action="store_true")
    modes.add_argument("--neural", action="store_true")
    parser.add_argument("--rotate", action="store_true")
    args = parser.parse_args()
    for root in args.roots:
        check(root, details=args.details, neural=args.neural, rotate=args.rotate)
