"""Supply intact narrow marks as counterexamples to trimming."""

import cv2 as cv
import numpy as np

from boundary_affinity import proposals
from boundary_utility import describe, gain
from normal_parts.data import read


def intact(patch, rng, thin):
    shape = np.zeros(patch.shape[:2], "B")
    if thin:
        points = rng.integers(6, 58, (3, 2), dtype=np.int32)
        cv.polylines(shape, [points], False, 1, int(rng.integers(1, 8)))
    else:
        center = tuple(rng.integers(20, 44, 2).tolist())
        axes = tuple(rng.integers(4, 22, 2).tolist())
        cv.ellipse(shape, center, axes, int(rng.integers(180)), 0, 360, 1, -1)
    alpha = cv.GaussianBlur(shape.astype("f"), (5, 5), rng.uniform(0.3, 1.4))[..., None]
    pigment = (
        rng.uniform(0, 255, 3)
        if rng.random() < 0.5
        else patch + rng.uniform(-100, 100, 3)
    )
    im = np.uint8(
        np.clip(patch + alpha * rng.uniform(0.4, 1) * (pigment - patch), 0, 255)
    )
    return im, shape.astype(bool)


def negatives(roots, net, seed):
    rng = np.random.default_rng(seed + 200)
    for root in roots:
        paths = sorted((root / "validation/good").glob("*.png"))
        for i in rng.permutation(len(paths))[:32]:
            im = read(paths[i])
            for _ in range(12):
                y, x = [rng.integers(s - 63) for s in im.shape[:2]]
                for thin in [False, True]:
                    image, prior = intact(im[y : y + 64, x : x + 64], rng, thin)
                    edited = proposals(net, image, prior, methods=("trim95",))["trim95"]
                    if not np.array_equal(prior, edited):
                        yield (
                            thin,
                            describe(image, prior, edited),
                            gain(prior, edited, prior),
                        )
