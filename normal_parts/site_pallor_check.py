"""Measure sensitivity to local loss of color on each tracked part."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_blend import Blend
from .site_field import Field
from .site_imprint import Imprint
from .site_inset import Inset
from .site_pallor import Pallor, registered
from .site_region_presence import Region


def challenge(model, images, index):
    rng = np.random.default_rng(39)
    scores = []
    mask = model.profiles[index].mask
    radius = max(1, round(np.sqrt(mask.sum()) / 12))
    positions = np.argwhere(
        cv.distanceTransform(mask.astype("B"), cv.DIST_L2, 5) > radius
    )
    if not len(positions):
        raise ValueError("No interior edit positions")
    for image in images:
        item = list(registered(model.blend, image))[index]
        if item is None:
            continue
        _, (x, y) = item
        dy, dx = positions[rng.integers(len(positions))]
        target = np.zeros(image.shape[:2], "B")
        cv.circle(target, (int(x + dx), int(y + dy)), radius, 1, -1)
        truth = target > 0
        changed = image.copy()
        changed[truth] = image[truth].max(1, keepdims=True)
        predictions = model.options(changed, np.zeros_like(truth))
        scores.append(
            [2 * (m & truth).sum() / (m.sum() + truth.sum()) for m in predictions]
        )
    return radius, np.array(scores).reshape(-1, len(model.names))


def check(root, seed):
    train, val, test = [
        load_normals(root / g / "good") for g in ("train", "validation", "test")
    ]
    region = Region.learn(train, val, seed)
    field = Field.learn(region, train, val, seed)
    inner = Inset.learn(region, train, val, seed)
    imprint = Imprint.learn(inner, train, val, seed)
    blend = Blend.learn(imprint, field, train, val, seed)
    model = Pallor.learn(blend, train, val, seed)
    if model is not None:
        print(seed, model.names)
        for j, profile in enumerate(model.profiles):
            if profile:
                radius, scores = challenge(model, test, j)
                print(
                    j,
                    radius,
                    len(scores),
                    (scores > 0).sum(0),
                    scores.mean(0) if len(scores) else None,
                )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    for seed in (42, 7):
        check(root, seed)
