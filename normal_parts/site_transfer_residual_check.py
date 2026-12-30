"""Measure transfer on held-out products using area budgets and calibrated Dice."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_transfer_residual as transfer
from .data import read
from .grid_context import describe
from .site_set_completion_check import metrics


def data(root):
    def encode(path):
        return describe(read(path), 32)

    paths = sorted(root.glob("test/*/*.png"))
    train, val = [
        np.stack([encode(p) for p in sorted(root.glob(split + "/good/*.png"))])
        for split in ("train", "validation")
    ]
    test = np.stack(list(map(encode, paths)))
    shape = read(paths[0]).shape[:2]
    truth = [
        None if p.parent.name == "good" else load_mask(root, p.parent.name, p, shape)
        for p in paths
    ]
    return train, val, test, paths, truth, shape


def areas(masks, shape, width=32):
    grid = np.arange(width**2, dtype="i").reshape(width, width)
    ids = cv.resize(grid, shape[::-1], interpolation=cv.INTER_NEAREST)
    size = np.bincount(ids.ravel(), minlength=width**2)
    truth = np.stack([
        np.zeros_like(size) if mask is None else np.bincount(ids[mask], minlength=len(size))
        for mask in masks
    ])
    return size, truth


def measure(scores, n, size, truth):
    limit = scores[:n].max()
    fields = scores[n:].reshape(len(truth), -1)
    pred = fields > limit
    rows = np.column_stack([pred @ size, truth.sum(1), (pred * truth).sum(1)])
    k = max(1, round(0.1 * fields.shape[1]))
    cutoff = np.partition(fields, -k, axis=1)[:, -k:]
    threshold = cutoff[:, :1]
    higher = fields > threshold
    equal = fields == threshold
    weight = (k - higher.sum(1)) / equal.sum(1)
    recall = ((higher + weight[:, None] * equal) * truth).sum(1) / truth.sum(1).clip(1)
    return rows, recall


def outline_counts(logits, n, size, truth):
    local, combined = [transfer.outlines(field, n) for field in logits]
    union = local[:, -1] | combined[:, -1]
    overlap = (local[:, -1] & combined[:, -1]).any((1, 2))
    maps = np.concatenate(
        [local, combined, union[:, None], (union & overlap[:, None, None])[:, None]],
        axis=1,
    )
    masks = maps.reshape(*maps.shape[:2], -1)
    return np.stack(
        [
            masks @ size,
            np.broadcast_to(truth.sum(1, keepdims=True), masks.shape[:2]),
            (masks * truth[:, None]).sum(2),
        ],
        axis=2,
    )


def compare(dataset, features, sources, target, seed):
    _, val, _, paths, masks, shape = dataset
    size, truth = areas(masks, shape)
    groups = [examples for root, examples in sources.items() if root != target]
    scores = {
        "local": features[:, :6].norm(dim=1).numpy(),
        "residual": features[:, 6:].norm(dim=1).numpy(),
    }
    for name, channels in [("local_net", slice(6)), ("combined_net", slice(None))]:
        model = transfer.fit([(x[:, channels], y) for x, y in groups], seed)
        scores[name] = transfer.score(model, features[:, channels])
    rows, recall = zip(*[
        measure(field, len(val), size, truth) for field in scores.values()
    ], strict=True)
    counts = outline_counts(
        [scores["local_net"], scores["combined_net"]], len(val), size, truth
    )
    return np.stack(rows, 1), np.stack(recall, 1), [p.parent.name for p in paths], counts


def report(name, rows, recall, labels, counts):
    for category, values in metrics(rows, labels).items():
        select = np.asarray(labels) == category if category != "combined" else rows[:, 0, 1] > 0
        print(name, category, [a.round(3).tolist() for a in values],
              "recall", (100 * recall[select].mean(0)).round(3).tolist(), flush=True)
    for category, values in metrics(counts, labels).items():
        print(name, category, "outlines", [a.round(3).tolist() for a in values], flush=True)


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    datasets = {root: data(root) for root in roots}
    sources, features = {}, {}
    for root, (train, val, test, *_) in datasets.items():
        sources[root] = transfer.examples(train)
        ref = transfer.Reference.learn(train)
        features[root] = ref.inputs(np.concatenate([val, test]))
    print("Order: local, residual, local network, combined network", flush=True)
    print("Outlines: peak, multiple scales, grown multi, grown peak for each network,"
          " then union and agreement of grown peak masks")
    for seed in (42, 7):
        collected = []
        for root in roots:
            values = compare(datasets[root], features[root], sources, root, seed)
            report(root.name, *values)
            collected.append(values)
        rows, recall, labels, counts = zip(*collected, strict=True)
        report(
            f"all {seed}", np.concatenate(rows), np.concatenate(recall),
            sum(labels, []), np.concatenate(counts)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(parser.parse_args().roots)
