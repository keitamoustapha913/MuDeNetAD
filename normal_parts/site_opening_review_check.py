"""Probe agreement on simulated openings before considering any prior warning."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_exterior import depthmap
from .site_inventory import Inventory


def examples(images):
    rng = np.random.default_rng(93)
    for i, image in enumerate(images):
        depth = depthmap(image)
        if depth is None:
            raise ValueError("An enclosure is required for this probe")
        y, x = rng.choice(np.argwhere(depth > 0.5 * depth.max()))
        mask = np.zeros(depth.shape, "B")
        radius = (5, 10, 15)[i % 3]
        cv.circle(mask, (x, y), radius, 1, -1)
        changed = image.copy()
        changed[mask > 0] = rng.choice(image[depth == 0], int(mask.sum()))
        yield radius, changed, mask.astype(bool)


def compare(review, validation):
    counts = {}
    for radius, image, truth in examples(validation):
        stats = counts.setdefault(
            radius, {"total": 0, "above_limit": 0, "agreement": 0}
        )
        stats["total"] += 1
        reading = review.measure(image)
        if reading is None:
            continue
        score, point, context = reading
        if score <= review.limit:
            continue
        stats["above_limit"] += 1
        field = cv.resize(context, truth.shape[::-1])
        _, labels = cv.connectedComponents(np.uint8(field > field.max() / 8))
        if (
            truth[point]
            and labels[point]
            and labels[point] == labels.flat[field.argmax()]
        ):
            stats["agreement"] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    for seed in (42, 7):
        model = Inventory.learn(train, validation, seed, opening_review=True)
        if model is None or model.opening_review is None:
            parser.error("No mobile enclosure model was fitted")
        print(seed, compare(model.opening_review, validation))
