"""Refit normal material regions after a camera rotation without using defect masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .data import load_normals
from .materials import compartments
from .spatial import SpatialNet, axis_split, separate


def fit_regions(images, seed):
    _, parts = compartments(images)
    if not parts:
        raise ValueError("No recurring material regions")
    masks = [p[::4, ::4] for p in parts]
    model = SpatialNet.learn(images, seed)
    field = model.appearance_field(images, masks[0].shape)
    return {
        fn.__name__: [region for mask in masks for region in fn(mask, field)]
        for fn in (axis_split, separate)
    }


def compare(a, b):
    """Match a region at most once and count an unmatched region as zero."""
    matrix = np.zeros((max(len(a), len(b)),) * 2)
    for i, first in enumerate(a):
        for j, second in enumerate(b):
            matrix[i, j] = (first & second).sum() / max(1, (first | second).sum())
    scores = matrix[linear_sum_assignment(-matrix)]
    return {
        "original": len(a),
        "refitted": len(b),
        "overlap": scores.tolist(),
        "mean_iou": float(scores.mean()),
    }


def check(normal, seed, angle):
    original = fit_regions(normal, seed)
    h, w = normal.shape[1:3]
    side = max(w, h)
    c, s = np.abs([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    scale = side / max(w * c + h * s, w * s + h * c)
    matrix = cv.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    matrix[:, 2] += [(side - w) / 2, (side - h) / 2]
    canvas = (side, side)
    rotated = np.stack(
        [cv.warpAffine(im, matrix, canvas, flags=cv.INTER_LINEAR) for im in normal]
    )
    fitted = fit_regions(rotated, seed)
    # Both masks use every fourth input pixel, starting at pixel zero.
    matrix[:, 2] /= 4
    result = {}
    for name, masks in original.items():
        aligned = [
            cv.warpAffine(
                np.uint8(m), matrix, fitted[name][0].shape[::-1], flags=cv.INTER_NEAREST
            )
            > 0
            for m in masks
        ]
        result[name] = compare(aligned, fitted[name])
    return {
        "seed": seed,
        "angle": angle,
        "training_images": len(normal),
        "results": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--angle", type=float, default=45)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(
        json.dumps(
            check(load_normals(args.root / "train/good"), args.seed, args.angle),
            indent=2,
        )
    )
