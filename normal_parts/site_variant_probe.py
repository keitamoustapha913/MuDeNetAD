"""Probe material transfer on registered healthy views at classifier resolution."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, pose, translate
from .site_motion_inventory import MotionInventory
from .site_variant_spread import (
    VariantSpread,
    infer,
    nearest,
    reduce_image,
    solid_region,
)


def probe(model, images, size=9):
    kernel = np.ones((size, size), "B")

    def sites(mask):
        return np.argwhere(cv.erode(mask.astype("B"), kernel, borderValue=0))

    sources = sites(model.support)
    destinations = sites(~model.seen & (reduce_image(model.template) > 0.5))
    if not len(sources) or not len(destinations):
        return None
    rng = np.random.default_rng(42)

    def sample(points):
        y, x = points[rng.integers(len(points))] - size // 2
        return np.s_[y : y + size, x : x + size]

    aligned = [reduce_image(translate(im, pose(im, model.template))) for im in images]
    scores = [[], []]
    for i, image in enumerate(aligned):
        dest = sample(destinations)
        for result, patch in zip(
            scores, (image[sample(sources)], aligned[i - 1][dest]), strict=True
        ):
            modified = image.copy()
            modified[dest] = patch
            k = nearest(modified[model.support][None], model.references)[0]
            material = infer(model.net, modified[None])[0, ..., k] > 0.5
            pred = solid_region(material & ~model.seen)
            result.append(
                200 * pred[dest].sum() / (size**2 + pred.sum())
                if pred.sum() > model.limit
                else 0
            )
    return (
        len(sources),
        len(destinations),
        [(np.count_nonzero(r), float(np.mean(r))) for r in scores],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    for seed in (42, 7):
        motion = MotionInventory.learn(
            train,
            validation,
            seed,
            foreground=True,
            motion_interior=True,
            motion_context=True,
            motion_frame=True,
        )
        if motion is not None:
            model = VariantSpread.learn(motion.detector, train, validation, seed)
            print(seed, probe(model, validation) if model is not None else None)
