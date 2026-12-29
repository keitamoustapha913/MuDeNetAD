"""Check whether grayscale predictions recover healthy paths without their color."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_gray_path as gray
from .data import load_normals
from .site_border_link import BorderLink
from .site_span_path import extract


def validate(bridge, images, net):
    totals = np.zeros(3, dtype=np.int64)
    recovered = eligible = 0
    for image in images:
        found = extract(bridge, image)
        if found is None:
            continue
        eligible += 1
        left, mask = found
        truth = np.zeros(bridge.orient(image).shape[:2], bool)
        truth[:, left : left + mask.shape[1]] = mask
        if bridge.axis:
            truth = truth.T
        totals[0] += truth.sum()
        proposal = gray.components(bridge, image, net)
        if proposal is None or proposal[0] <= 0.8:
            continue
        recovered += 1
        pred = proposal[1]
        totals[1] += pred.sum()
        totals[2] += (pred & truth).sum()
    return (
        eligible,
        recovered,
        totals.tolist(),
        200 * totals[2] / max(1, totals[:2].sum()),
    )


def check(root):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    for seed in (42, 7):
        model = BorderLink.learn(train, val, seed)
        if model is None:
            continue
        rows = gray.samples(model.bridge, train, seed)
        if rows is None:
            continue
        for shuffled in (False, True):
            net = gray.fit(rows, seed, shuffle=shuffled)
            print(
                seed,
                "shuffled" if shuffled else "matched",
                validate(model.bridge, val, net),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    check(parser.parse_args().root)
