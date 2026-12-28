"""Probe pair verification on unedited and deliberately mismatched healthy features."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import reciprocal_footprint as footprint
from . import reciprocal_scale, reciprocal_tilt, reciprocal_verify
from .data import load_normals
from .reciprocal_surface_check import grid


def probes(frames, colors, n, width):
    """Use one cyclic permutation, including accidental compatible replacements."""
    held = frames[n:]
    spans = colors[n:]
    shifted = held.copy()
    shifted[:, 0, 1] += np.median(frames[:n, :, 4]) * width * 10 / 3
    exchanged = held.copy()
    exchanged[:, 1] = np.roll(held[:, 1], 1, axis=0)
    return (
        np.concatenate([frames, shifted, exchanged, held]),
        np.concatenate([colors, spans, spans, np.roll(spans, 1, axis=0)]),
    )


def evaluate(train, val, axis, width):
    split = len(train) * 5 // 6
    images = np.concatenate([grid(group, axis) for group in (train, val)])
    light = footprint.brightness(images)
    masks = footprint.footprints(light, footprint.otsu(light[:split]))
    gap, color = footprint.between(images, masks)
    cut = footprint.otsu(color[:split][gap[:split]])
    colors = reciprocal_scale.appearance(images, gap, cut)
    frames = reciprocal_tilt.observations(
        train[:split], train[split:], val, axis, colors, width
    )
    inputs = probes(frames, colors, len(train), width)
    for seed in (42, 7, 13):
        decisions = reciprocal_verify.compatible(
            *inputs, width, split, len(train), seed
        )
        if not decisions:
            raise ValueError(
                "Both ends must be measurable throughout fitting and calibration"
            )
        for name, accepted in decisions.items():
            print(
                seed, name, len(val), (~accepted.reshape(4, len(val))).sum(1).tolist()
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--width", type=float, required=True)
    parser.add_argument("--vertical", action="store_true")
    args = parser.parse_args()
    evaluate(
        load_normals(args.root / "train/good"),
        load_normals(args.root / "validation/good"),
        args.vertical,
        args.width,
    )
