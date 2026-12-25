"""Measure masked type recovery with count-preserving swaps of normal patches."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .aligned_types import AlignedTypes, codes, inputs
from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_inventory import LandmarkInventory
from .mobile_parts import MobileInventory, radial
from .patch_break import align, patches


def exchanges(rows, labels):
    """Use every source slot once per condition with a different donor image."""
    if len(rows) < 2:
        raise ValueError("Need at least two normal sets")
    same, different = [], []
    for i, current in enumerate(labels):
        donor = (i + 1) % len(rows)
        for j, kind in enumerate(current):
            match = np.flatnonzero(labels[donor] == kind)
            other = np.flatnonzero(labels[donor] != kind)
            if not len(match) or not len(other):
                continue
            for batch, choices in ((same, match), (different, other)):
                sample = rows[i].copy()
                sample[j] = rows[donor, choices[j % len(choices)]]
                batch.append(sample)
    if not same:
        raise ValueError("No matched exchange controls")
    return np.stack(same), np.stack(different)


def evaluate(net, mobile, images):
    points = [mobile.locate(im) for im in images]
    count = len(points[0]) - 1
    # Assign donor labels using the earlier radial classifier, independently
    # of the aligned network and its pseudo-labels.
    descriptors = np.stack(
        [
            radial(im, p[:-1], mobile.radius)
            for im, p in zip(images, points, strict=True)
        ]
    )
    labels = mobile.types.identify(descriptors)[0]
    tiles, _ = align(patches(images, points), net.template)
    same, different = exchanges(tiles.reshape(len(images), count, 48, 48), labels)
    return {
        "images": len(images),
        "original_alerts": int(net.decisions(tiles, count).sum()),
        "exchanges_per_condition": len(same),
        "same_type_alerts": int(net.decisions(same, count).sum()),
        "different_type_alerts": int(net.decisions(different, count).sum()),
    }


def count_control(net, mobile, images):
    """Compare context and explicit counts on the same strong, complete sets."""
    points = np.stack([mobile.locate(im) for im in images])
    keep = (points[:, -2, 2] >= mobile.ceiling) & (
        points[:, -1, 2] < (mobile.floor + mobile.ceiling) / 2
    )
    if not keep.any():
        return {"eligible": 0}
    count = points.shape[1] - 1
    tiles, _ = align(patches(images[keep], points[keep]), net.template)
    own, other = net.measure(inputs(tiles, count))
    labels, margin = net.teacher.identify(codes(tiles, count))
    valid = (margin >= 0.5 * net.teacher.limit) & (labels == own.argmax(-1)).all(1)
    expected = net.teacher.expected
    observed = np.eye(len(expected))[labels].sum(1)
    mismatch = (observed != expected).any(1)
    context = (own.argmax(-1) != other.argmax(-1)).any(1)
    active = net.decisions(tiles, count)
    return {
        "eligible": int(keep.sum()),
        "count_only": int(mismatch.sum()),
        "check_count": int((mismatch & valid).sum()),
        "context_only": int(context.sum()),
        "neural": int(active.sum()),
        "count_disagrees": np.flatnonzero(keep)[active != (mismatch & valid)].tolist(),
    }


def check(root, seed, *, compare_counts=False):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    landmarks = learn_landmarks(train, seed, refine=True)
    if landmarks is None:
        raise ValueError("No recurring primary landmarks")
    inventory = LandmarkInventory.learn(landmarks, validation)
    if inventory is None:
        raise ValueError("No stable inventory")
    mobile = MobileInventory.learn(
        inventory, train, validation, seed, checked=True, patch_search=True
    )
    if mobile is None:
        raise ValueError("No stable mobile inventory")
    net = AlignedTypes.learn(mobile, train, validation, seed)
    if net is None:
        raise ValueError("No stable aligned types")
    result = {
        k: evaluate(net, mobile, load_normals(root / k))
        for k in ("validation/good", "test/good")
    }

    if compare_counts:
        result["counts"] = {
            k: count_control(net, mobile, load_normals(root / k))
            for k in (
                "validation/good",
                "test/good",
                "test/logical_anomalies",
                "test/structural_anomalies",
            )
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare-counts", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(
        json.dumps(
            check(args.root, args.seed, compare_counts=args.compare_counts), indent=2
        )
    )
