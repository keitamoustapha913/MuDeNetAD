"""Compare position-free and spatially constrained patch matches across products."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree

from . import site_transfer_residual as tr
from . import site_transfer_residual_check as rc


def correspond(train, data):
    """Match against healthy training patches. Reserve 64 photos to scale errors."""
    if len(train) <= 64:
        raise ValueError("Need reference photos in addition to the 64 scale examples")
    fit, held = train[:-64], train[-64:]
    scale = fit.std((0, 1, 2)).clip(1)
    h, w, c = fit.shape[1:]
    coords = np.indices((h, w)).transpose(1, 2, 0) / [h, w]

    def points(x):
        return np.concatenate(
            [x / scale, np.broadcast_to(coords, (*x.shape[:3], 2))], -1
        ).reshape(-1, c + 2)

    bank = points(fit)
    query = points(np.concatenate([held, data]))
    channels = []
    for weight in (0, 4):
        k = c + 2 if weight else c
        weights = np.array([1] * c + [weight] * (k - c))
        keys = bank[:, :k] * weights
        queries = query[:, :k] * weights
        tree = cKDTree(keys)
        _, ids = tree.query(queries, eps=0.1)
        diff = np.abs(queries - keys[ids]).reshape(-1, h, w, k)
        rms = np.sqrt(np.mean(diff[:64] ** 2, 0)).clip(0.01)
        channels.append(np.log1p(diff[64:] / rms))
    return torch.tensor(
        np.concatenate(channels, -1).transpose(0, 3, 1, 2), dtype=torch.float32
    ).contiguous()


def prep(train, val, test):
    clean, modified, _ = tr.training_edits(train)
    return (
        correspond(train[:-48], np.concatenate([clean, modified])),
        correspond(train, np.concatenate([val, test])),
    )


def report(name, rows, recall, labels):
    for category, values in rc.metrics(rows, labels).items():
        select = (
            np.asarray(labels) == category
            if category != "combined"
            else rows[:, 0, 1] > 0
        )
        print(
            name,
            category,
            [a.round(3).tolist() for a in values],
            "recall",
            (100 * recall[select].mean(0)).round(3).tolist(),
            flush=True,
        )


def probe(seed, roots, datasets, sources, features, cs):
    output = []
    for root in roots:
        _, val, _, paths, truth, shape = datasets[root]
        size, targets = rc.areas(truth, shape)
        labels = [p.parent.name for p in paths]
        fields = [
            cs[root][1][:, part].norm(dim=1).numpy()
            for part in (slice(6), slice(6, None))
        ]
        for part in (slice(12), slice(12, 18), slice(12, None), slice(None)):
            examples = [
                (torch.cat([x, cs[r][0]], 1)[:, part], y)
                for r, (x, y) in sources.items()
                if r != root
            ]
            model = tr.fit(examples, seed)
            fields.append(
                tr.score(model, torch.cat([features[root], cs[root][1]], 1)[:, part])
            )
        recalls, rows = [], []
        for i, scores in enumerate(fields):
            row, recall = rc.measure(scores, len(val), size, targets)
            if i >= 2:
                pred = tr.outlines(scores, len(val))[:, -1].reshape(len(paths), -1)
                row[:, 0] = pred @ size
                row[:, 2] = (pred * targets).sum(1)
            rows.append(row)
            recalls.append(recall)
        output.append((np.stack(rows, 1), np.stack(recalls, 1), labels))
        report(f"{root.name} {seed}", *output[-1])
    rows, recall, labels = zip(*output, strict=True)
    return (
        np.concatenate(rows),
        np.concatenate(recall),
        [label for group in labels for label in group],
    )


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    datasets = {root: rc.data(root) for root in roots}
    sources, features, cs = {}, {}, {}
    for root, (train, val, test, *_) in datasets.items():
        sources[root] = tr.examples(train)
        features[root] = tr.Reference.learn(train).inputs(np.concatenate([val, test]))
        cs[root] = prep(train, val, test)
    print("Scores: free, spatial. Networks: fixed, free, both matches, all evidence")
    for seed in (42, 7):
        report(f"all {seed}", *probe(seed, roots, datasets, sources, features, cs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(parser.parse_args().roots)
