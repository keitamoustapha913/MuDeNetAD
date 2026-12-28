"""Probe whether discovery follows the number of sites in generated healthy scenes."""

import cv2 as cv
import numpy as np
import torch

from .site_mass_geometry import Geometry, alignment
from .site_stable_mass import StableMass


def scene(shape, seed, missing=None, spacing=64):
    h, w = shape
    rng = np.random.default_rng(seed)
    image = np.full((h * spacing, w * spacing, 3), 40, "B")
    image[::spacing, :] = 150
    image[:, ::spacing] = 150
    target = np.zeros(image.shape[:2], bool)
    for i in range(h):
        for j in range(w):
            x, y = np.array([j, i]) * spacing + rng.integers(10, spacing - 10, 2)
            if i * w + j == missing:
                target[
                    i * spacing : (i + 1) * spacing, j * spacing : (j + 1) * spacing
                ] = True
            else:
                image[y - 5 : y + 5, x - 8 : x + 8] = (33, 155, 235)
    return image, target


def probe(shape, seed):
    train = np.stack([scene(shape, i)[0] for i in range(120)])
    validation = np.stack([scene(shape, i)[0] for i in range(120, 150)])
    geometry = Geometry.learn(train, seed)
    if geometry is None:
        return {"sites": 0}
    centers = geometry.refine(train, borders=True)
    rank = alignment(validation, centers)
    model = StableMass.learn(train, centers, seed)
    alarms = sum(model.predict(im).any() for im in validation)
    held_out = 0
    dice = []
    for i in range(60):
        held_out += model.predict(scene(shape, 150 + i)[0]).any()
        image, truth = scene(shape, 150 + i, i % int(np.prod(shape)))
        mask = model.predict(image)
        dice.append(200 * (mask & truth).sum() / (mask.sum() + truth.sum()))
    return {
        "sites": len(centers),
        "rank": round(rank, 5),
        "validation": int(alarms),
        "healthy": int(held_out),
        "hits": int(np.count_nonzero(dice)),
        "mean": round(float(np.mean(dice)), 2),
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for layout in ((2, 3), (3, 4), (2, 5)):
        for start in (42, 7):
            print(layout, start, probe(layout, start), flush=True)
