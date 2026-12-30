"""Estimate missing and surplus patch types from healthy photos across products."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree

from . import site_patch_match as pm
from . import site_transfer_residual as tr
from . import site_transfer_residual_check as rc


def count_regions(ids, k):
    """Count separate eight-connected islands for each appearance type."""
    counts = np.zeros((len(ids), k), dtype=int)
    for row, grid in zip(counts, ids, strict=True):
        for label in np.unique(grid):
            row[label] = cv.connectedComponents(np.uint8(grid == label))[0] - 1
    return counts


def inventory(train, data, k=64, *, islands=False):
    """Learn a vocabulary on training patches alone and project counts onto the grid."""
    h, w, c = train.shape[1:]
    if len(train) < 2 or not 2 <= k <= min(32768, len(train) * h * w):
        raise ValueError(
            "Need at least two photos and enough patches for the vocabulary"
        )
    scale = train.std((0, 1, 2)).clip(1)
    rng = np.random.default_rng(42)
    flat = train.reshape(-1, c)
    sample = flat[rng.choice(len(flat), min(32768, len(flat)), replace=False)] / scale
    centers = sample[:k]
    for _ in range(12):
        ids = cKDTree(centers).query(sample)[1]
        sums = np.zeros((k, c))
        np.add.at(sums, ids, sample)
        n = np.bincount(ids, minlength=k)
        centers = np.where(n[:, None] > 0, sums / n[:, None].clip(1), centers)
    tree = cKDTree(centers)

    def code(x):
        return tree.query(x / scale)[1].reshape(len(x), -1)

    ref, query = code(train), code(data)

    def counts(ids):
        if islands:
            return count_regions(ids.reshape(-1, h, w), k)
        return np.stack([np.bincount(row, minlength=k) for row in ids])

    base = counts(ref)
    delta = counts(query) - base.mean(0)
    z = delta / base.std(0).clip(1)
    cov = np.cov(base.T) + np.eye(k)
    precision = np.linalg.inv(cov)
    # Conditional residual under a regularized Gaussian model of co-occurrence.
    conditional = (delta @ precision) / np.sqrt(precision.diagonal())
    # Project deficits through normal occupancy because missing patches have no observed location.
    freq = np.stack([np.bincount(col, minlength=k) for col in ref.T]) / len(ref)
    surprise = -np.log(freq[np.arange(h * w), query] + 1 / len(ref))
    average_area = np.bincount(ref.ravel(), minlength=k) / len(ref)
    rarity = -np.log((average_area[query] + 1) / (h * w + 1))
    out = [surprise, rarity]
    for score in [z, conditional]:
        extra = np.take_along_axis(score, query, axis=1)
        missing = np.maximum(-score, 0) @ freq.T
        out.extend([np.arcsinh(extra), np.arcsinh(missing)])
    return torch.tensor(
        np.stack(out, 1).reshape(len(data), -1, h, w), dtype=torch.float32
    )


def make_counts(train, val, test, *, islands=False):
    clean, modified, _ = tr.training_edits(train)

    def build(reference, queries):
        return torch.cat(
            [inventory(reference, queries, k, islands=islands) for k in (16, 64)], 1
        )

    return (
        build(train[:-48], np.concatenate([clean, modified])),
        build(train, np.concatenate([val, test])),
    )


def inputs(pair, hist, level):
    """Keep the input width and initialization fixed across ablations."""
    if level not in range(4):
        raise ValueError("Expected an evidence level from zero to three")
    context = hist.clone()
    if level == 0:
        context.zero_()
    elif level == 1:
        context[:, [2, 3, 4, 5, 8, 9, 10, 11]] = 0
    elif level == 2:
        context[:, [4, 5, 10, 11]] = 0
    return torch.cat([pair, context], 1)


def component_score(field):
    """Pool positive logits over each eight-connected component."""
    _, ids = cv.connectedComponents(np.uint8(field > 0))
    sums = np.bincount(ids.ravel(), weights=field.clip(0).ravel())
    areas = np.bincount(ids.ravel())
    return np.stack([sums[ids], (sums / np.sqrt(areas.clip(1)))[ids]])


def compare_regions(fields, n):
    pooled = np.stack([component_score(f) for f in fields])
    flags = pooled[n:] > pooled[:n].max((0, 2, 3), keepdims=True)
    peak = tr.outlines(fields, n)[:, -1]
    return np.stack(
        [peak, flags[:, 0], flags[:, 1], peak | flags[:, 0], peak & flags[:, 0]], 1
    )


def compare(seed, roots, datasets, cs, inv, regions=False, islands=None):
    output = []
    targets_by_root = {}
    for r in roots:
        clean, _, masks = tr.training_edits(datasets[r][0])
        targets_by_root[r] = torch.from_numpy(
            np.concatenate([np.zeros(clean.shape[:3], bool), masks])
        ).float()
    for root in roots:
        _, val, _, paths, truth, shape = datasets[root]
        size, targets = rc.areas(truth, shape)
        labels = [p.parent.name for p in paths]
        rows, recalls = [], []

        def predict(bank, level, root=root):
            groups = []
            for r in roots:
                if r == root:
                    continue
                groups.append((inputs(cs[r][0], bank[r][0], level), targets_by_root[r]))
            model = tr.fit(groups, seed)
            return tr.score(model, inputs(cs[root][1], bank[root][1], level))

        if islands is not None:
            area, separate = predict(inv, 3), predict(islands, 3)
            fields = [area, separate, (area + separate) / 2]
        else:
            fields = [predict(inv, level) for level in ([3] if regions else range(4))]
        for scores in fields:
            if regions:
                masks = compare_regions(scores, len(val)).reshape(len(paths), 5, -1)
                region_rows = np.stack(
                    [
                        masks @ size,
                        np.broadcast_to(targets.sum(1, keepdims=True), masks.shape[:2]),
                        (masks * targets[:, None]).sum(2),
                    ],
                    2,
                )
                output.append((region_rows, None, labels))
                print(root.name, seed, rc.metrics(region_rows, labels), flush=True)
                continue
            row, recall = rc.measure(scores, len(val), size, targets)
            pred = tr.outlines(scores, len(val))[:, -1].reshape(len(paths), -1)
            row[:, 0] = pred @ size
            row[:, 2] = (pred * targets).sum(1)
            rows.append(row)
            recalls.append(recall)
        if not regions:
            output.append((np.stack(rows, 1), np.stack(recalls, 1), labels))
            pm.report(f"{root.name} {seed}", *output[-1])
    rows, recalls, labels = zip(*output, strict=True)
    return (
        np.concatenate(rows),
        None if regions else np.concatenate(recalls),
        [label for group in labels for label in group],
    )


def run(roots, regions=False, islands=False):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    datasets = {root: rc.data(root) for root in roots}
    matches, counts = {}, {}
    separate = {} if islands else None
    for root, (train, val, test, *_) in datasets.items():
        matches[root] = pm.prep(train, val, test)
        counts[root] = make_counts(train, val, test)
        if islands:
            separate[root] = make_counts(train, val, test, islands=True)
    if islands:
        print("Count units: area, connected regions, mean of both logits")
    elif regions:
        print("Region scores: peak, sum, normalized sum, union, intersection")
    else:
        print("Cumulative evidence: matching, frequencies, counts, conditional counts")
    for seed in (42, 7):
        rows, recalls, labels = compare(
            seed, roots, datasets, matches, counts, regions, separate
        )
        if regions:
            print("all", seed, rc.metrics(rows, labels), flush=True)
        else:
            pm.report(f"all {seed}", rows, recalls, labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--regions", action="store_true")
    mode.add_argument("--islands", action="store_true")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = parser.parse_args()
    run(args.roots, args.regions, args.islands)
