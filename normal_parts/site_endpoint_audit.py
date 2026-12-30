"""Measure screw tip errors on normal validation images with contour references."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import extent_dense as dense
from . import extent_sets, site_endpoint_circle, site_endpoint_search, site_profile_completion
from . import site_profile_direction as direction
from .data import load_normals


@torch.no_grad()
def errors(image, pair, detector, orient, net):
    """Compare one direction with joint search, starting at identical anchors."""
    scale = detector[3]
    start, end = pair.transpose(1, 0, 2)
    axis = end - start
    anchors = start + axis * scale * 0.65 / np.linalg.norm(axis, axis=1, keepdims=True)
    logits = orient(direction.views(image, anchors, scale)).squeeze(-1).numpy()
    angles = logits.argmax(1) * 3

    def distance(grid, lengths):
        tips = grid[np.arange(2), 24, lengths.clip(0, grid.shape[2] - 1)]
        return np.linalg.norm(tips - end, axis=1)

    strips, grid = dense.sample(image, anchors, scale, angles[:, None], compact=False)
    original = distance(grid[:, 0], dense.measure(detector[2], strips[:, 0]))
    lengths, axes = site_endpoint_search.search(image, anchors, angles, scale, net)
    joint = distance(axes, lengths)
    scores, grid = site_endpoint_circle.scores(image, anchors, scale, logits, net)
    comparisons = [original, joint]
    for weight in (0, 1, 0.5):
        ends, axes = site_endpoint_circle.choose(scores, grid, logits, weight)
        comparisons.append(distance(axes, ends))
    return np.column_stack(comparisons)


def audit(root, seeds):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    sizes = extent_sets.modes([extent_sets.proposals(im) for im in train[::3]])
    references = [
        (im, pair)
        for im in validation
        if (pair := dense.teachers(im, sizes)) is not None
    ]
    if not references:
        raise ValueError("No validation images have paired contour references")
    print("Paired references", len(references), "of", len(validation))
    for seed in seeds:
        detector, pairs, selected = site_profile_completion.fit(train, sizes, seed)
        scale = detector[3]
        spans = np.linalg.norm(pairs[:, :, 1] - pairs[:, :, 0], axis=2)
        expected = np.rint(np.median(spans, axis=0) / scale * 10 - 1.5).astype(int)
        orient = direction.direction(selected, pairs, scale, seed)
        for distant in (False, True):
            net = site_endpoint_search.fit(
                selected, pairs, scale, expected, seed, distant_negatives=distant
            )
            distances = np.concatenate(
                [errors(im, pair, detector, orient, net) for im, pair in references]
            )
            print("Distant negatives", distant)
            print("Seed", seed, "tips", len(distances), "scale", scale)
            print("Single, joint, full search with direction weights 0 / 1 / 0.5")
            print("Mean in pixels", distances.mean(0))
            print("Median / p90 / max in pixels")
            print(np.percentile(distances, [50, 90, 100], axis=0))
            print("Within scale", (distances < scale).sum(0))
            print("Joint closer", (distances[:, 1] < distances[:, 0]).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7])
    args = parser.parse_args()
    cv.setNumThreads(1)
    audit(args.root, args.seeds)
