"""Generate intact strokes with unequal visibility across the marked area."""

import cv2 as cv
import numpy as np

from boundary_affinity import proposals
from boundary_negatives import intact
from boundary_utility import describe, gain
from normal_parts.data import read


def fade(patch, painted, mask, rng):
    # A band of weak pigment near the edge is still part of the damage.
    depth = cv.distanceTransform(mask.astype("B"), cv.DIST_L2, 5)
    width = rng.uniform(0.5, 2.5)
    strength = np.where(depth > width, 1.0, 0.1)
    delta = painted.astype(float) - patch

    def blend(alpha):
        return np.rint(patch + delta * alpha).astype("B")

    return blend(strength[mask].mean()), blend(strength[..., None])


def pairs(roots, net, seed):
    rng = np.random.default_rng(seed + 200)
    fading = np.random.default_rng(seed + 300)
    for root in roots:
        paths = sorted((root / "validation/good").glob("*.png"))
        for i in rng.permutation(len(paths))[:32]:
            im = read(paths[i])
            for _ in range(12):
                y, x = [rng.integers(s - 63) for s in im.shape[:2]]
                patch = im[y : y + 64, x : x + 64]
                # Consume the ellipse draws to match the previous stroke experiment.
                intact(patch, rng, False)
                painted, prior = intact(patch, rng, True)
                for name, image in zip(
                    ("uniform", "faded"),
                    fade(patch, painted, prior, fading),
                    strict=True,
                ):
                    edited = proposals(net, image, prior, methods=("trim95",))["trim95"]
                    if not np.array_equal(prior, edited):
                        yield (
                            name,
                            describe(image, prior, edited),
                            gain(prior, edited, prior),
                        )
