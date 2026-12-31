"""Find interrupted support in an apparently complete length inventory."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import extent_sets as ext
from .data import read
from .length_alignment import align, bank_for, render
from .length_completion import contexts, discover_sizes, groups, learn
from .logical_scan_check import count
from .mobile_partners import width
from .role_vacancy_check import GROUPS


def support(reference):
    delta = reference[1] - reference[0]
    rows, cols = np.where(delta > 0.7 * delta.max())
    rows, cols = np.unique(rows), np.unique(cols)
    if len(rows) < 2 or not len(cols):
        return None
    offsets = np.arange(2, len(rows) + 1)
    sides = np.r_[rows.min() - offsets, rows.max() + offsets]
    if sides.min() < 0 or sides.max() >= delta.shape[0]:
        return None
    return rows, cols, sides


def interruption(patch, region):
    rows, cols, sides = region
    strip = patch[:, cols].astype(float)
    profile = strip[rows].max(axis=0)
    weakest = np.sort(profile)[: (len(cols) + 2) // 3]
    return float(strip[sides].mean() - weakest.mean())


def select(image, rows, sizes, reference):
    items = groups(rows, sizes, levels=2)
    if {k for k, _ in items} != {0, 1}:
        return None
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    pair = [
        max(
            (
                align(gray, rows[ids], sizes, reference)
                for k, ids in items
                if k == label
            ),
            key=lambda pose: pose[0].max(),
        )
        for label in (0, 1)
    ]
    centers = [o + a * sizes[0] / 2 for _, o, a, _ in pair]
    if np.linalg.norm(centers[0] - centers[1]) < 0.32 * sizes[0]:
        return None
    return pair, len(items)


def calibrate(values):
    if len(values) < 12:
        return None
    spread = np.median(np.abs(np.asarray(values) - np.median(values)))
    return [float(max(values)), float(max(values) + spread)]


def prepare(root):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    return prepare_sample(images)


def prepare_sample(images, *, paired=True):
    sizes = discover_sizes(
        [ext.proposals(im) for im in images], minimum=2 if paired else 1
    )
    if sizes is None or (paired and len(sizes) != 2):
        return None
    rows = [ext.proposals(im, min_ratio=1.65) for im in images]
    sets = [sorted(k for k, _ in groups(r, sizes)) for r in rows]
    inventory, frequency = Counter(map(tuple, sets)).most_common(1)[0]
    if paired and inventory != (0, 1):
        return None
    if not paired and (
        len(inventory) < 2
        or frequency * 2 <= len(sets)
        or set(inventory) != set(range(len(sizes)))
    ):
        return None
    bank = bank_for(images, rows, sizes, inventory)
    if bank is None:
        return None
    reference = np.stack([np.median(b, axis=0) for b in bank]).astype("f")
    _, span = width(
        [ext.crops(im, r, sizes.min()) for im, r in zip(images, rows, strict=True)],
        sizes,
    )
    if not 0 < span < min(sizes):
        return None
    return images, rows, sizes, sets, reference, span


def fit_normal(images, validation, seeds=(42, 7)):
    data = prepare_sample(images)
    if data is None:
        return None
    images, rows, sizes, sets, reference, span = data
    region = support(reference)
    if region is None:
        return None
    labels = [0, 0]
    x, _ = contexts(labels, len(sizes))
    for seed in seeds:
        model = learn(sets, len(sizes), seed)
        if model is None or model[1] != 2:
            return None
        targets = model[0](x).argmax(1).tolist()
        if targets != [1, 1]:
            return None

    def evaluate(im, r):
        choice = select(im, r, sizes, reference)
        if choice is None:
            return None
        pair, candidates = choice
        return interruption(pair[1][-1], region), candidates, pair

    scores = []
    for im, r in zip(images, rows, strict=True):
        result = evaluate(im, r)
        if result is not None:
            scores.append(result[0])
    for im in validation:
        result = evaluate(im, ext.proposals(im, min_ratio=1.65))
        if result is not None:
            scores.append(result[0])
    cutoffs = calibrate(scores)
    if cutoffs is None:
        return None
    records = {"region": [a.tolist() for a in region], "scores": scores, "images": {}}
    return evaluate, cutoffs, records, sizes, labels, targets, span


def collect(root):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    validation = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    fitted = fit_normal(images, validation)
    if fitted is None:
        return None
    evaluate, cutoffs, records, sizes, labels, targets, span = fitted
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            result = evaluate(im, ext.proposals(im, min_ratio=1.65))
            if result is None or result[0] <= cutoffs[0]:
                continue
            score, n, pair = result
            pred = render(pair, sizes, labels, targets, span, im.shape[:2])
            truth = (
                np.zeros_like(pred)
                if group == "good"
                else load_mask(root, group, path, im.shape[:2])
            )
            records["images"][group + "/" + path.stem] = [score, n, *count(pred, truth)]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
