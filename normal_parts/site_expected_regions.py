"""Learn spatial regions from healthy variation and compare local to wide context."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage

from . import site_patch_inventory as pi
from . import site_patch_match as pm
from . import site_transfer_residual as tr
from . import site_transfer_residual_check as rc
from .site_crop_identity import best_outline


def partitions(train, blocks=False):
    h, w, c = train.shape[1:]
    y, x = np.indices((h, w))
    if blocks:
        return [((y * s // h) * s + x * s // w).ravel() for s in (4, 8)]
    center = train.mean(0)
    scale = train.std((0, 1, 2)).clip(1)
    appearance = (center / scale).reshape(h * w, c)
    variation = (
        ((train - center) / train.std(0).clip(3))
        .transpose(1, 2, 0, 3)
        .reshape(h * w, -1)
    )
    coords = np.stack([y / h, x / w], -1).reshape(-1, 2)
    features = np.concatenate(
        [appearance, variation / np.sqrt(len(train)), coords * 8], 1
    )
    tree = linkage(features, method="ward")
    groups = []
    for count in (16, 64):
        ids = fcluster(tree, count, criterion="maxclust") - 1
        # Equal merge heights can drop several regions at the same threshold.
        if ids.max() + 1 != count:
            ids = cut_tree(tree, n_clusters=count).ravel()
        groups.append(ids)
    return groups


def standardize(means, n, leave_out):
    """Keep calibration photos from pulling their own scores toward zero."""
    if n < 2 or n >= len(means):
        raise ValueError("Need at least two calibration images and one query")
    healthy = means[:n]
    z = (means - healthy.mean(0)) / healthy.std(0).clip(0.25)
    if leave_out:
        x = healthy.astype(np.float64)
        center = (x.sum(0) - x) / (n - 1)
        second = ((x * x).sum(0) - x * x) / (n - 1)
        z[:n] = (x - center) / np.sqrt((second - center**2).clip(0.25**2))
    return z


def region_votes(scores, n, groups, leave_out=False):
    flat = scores.reshape(len(scores), -1)
    values = []
    for ids in groups:
        weights = np.eye(ids.max() + 1, dtype="f")[ids]
        means = flat @ weights / weights.sum(0).clip(1)
        z = standardize(means, n, leave_out)
        values.append(z[:, ids])
    field = np.mean(values, axis=0).reshape(scores.shape)
    return field[n:] > field[:n].max()


def assess(fields, n, partitions, leave_out=False):
    rows = []
    for scores in fields:
        base = tr.outlines(scores, n)[:, -1]
        rows.append(base)
        for groups in partitions:
            vote = region_votes(scores, n, groups, leave_out)
            rows.extend([vote, base | vote])
    return np.stack(rows, 1)


def evaluate_context(datasets, roots, seed, maps, leave_out=False):
    output = []
    for r in roots:
        train, val, _, paths, truth, shape = datasets[r]
        groups = [partitions(train, b) for b in (True, False)]
        size, targets = rc.areas(truth, shape)
        labels = [p.parent.name for p in paths]
        masks = assess([m[r] for m in maps], len(val), groups, leave_out).reshape(
            len(paths), -1, len(size)
        )
        rows = np.stack(
            [
                masks @ size,
                np.broadcast_to(targets.sum(1, keepdims=True), masks.shape[:2]),
                (masks * targets[:, None]).sum(2),
            ],
            2,
        )
        output.append((rows, labels))
        print(seed, r.name, rc.metrics(rows, labels), flush=True)
    return np.concatenate([o[0] for o in output]), [
        label for _, labels in output for label in labels
    ]


def ceilings(train, truth, shape):
    results = []
    for blocks in (True, False):
        for ids in partitions(train, blocks):
            mask = cv.resize(
                (ids + 1).reshape(train.shape[1:3]).astype("B"),
                shape[::-1],
                interpolation=cv.INTER_NEAREST,
            )
            results.append([0 if t is None else best_outline(mask, t) for t in truth])
    return np.array(results).T


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    datasets = {r: rc.data(r) for r in roots}
    sources, queries = {}, {}
    bounds = []
    for r, (train, val, test, paths, truth, shape) in datasets.items():
        matches = pm.prep(train, val, test)
        counts = pi.make_counts(train, val, test)
        clean, _, masks = tr.training_edits(train)
        labels = torch.from_numpy(
            np.concatenate([np.zeros(clean.shape[:3], bool), masks])
        ).float()
        sources[r] = (torch.cat([matches[0], counts[0]], 1), labels)
        queries[r] = torch.cat([matches[1], counts[1]], 1)
        upper = ceilings(train, truth, shape)
        bounds.append(upper)
        for category in ("logical_anomalies", "structural_anomalies"):
            selected = np.array([p.parent.name == category for p in paths])
            print(r.name, category, "ceilings", upper[selected].mean(0), flush=True)
    print(
        "Network order: shallow, deep, dilated. Masks: peak, blocks, peak plus blocks, learned regions, peak plus learned regions"
    )
    for seed in (42, 7):
        maps = []
        for dilation in ((1,), (1, 1, 1, 1), (1, 2, 4, 8)):
            fields = {}
            for r in roots:
                groups = [sources[q] for q in roots if q != r]
                model = tr.fit(groups, seed, dilations=dilation)
                fields[r] = tr.score(model, queries[r])
            maps.append(fields)
        for leave_out in (False, True):
            print("Leave-one-out calibration", leave_out, flush=True)
            rows, categories = evaluate_context(datasets, roots, seed, maps, leave_out)
            print(seed, "all", rc.metrics(rows, categories), flush=True)
        for category in ("logical_anomalies", "structural_anomalies"):
            print(
                category,
                "ceiling",
                np.concatenate(bounds)[np.array(categories) == category].mean(0),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(parser.parse_args().roots)
