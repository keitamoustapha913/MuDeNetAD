"""Measure generalization to changes in the geometry and tint of simulated layers."""

import cv2 as cv
import numpy as np

from .data import load_normals, read
from .film_context_check import Comparison, measure
from .film_layers import blob
from .ring_color_check import discover, main


def variants(image, row, rng):
    x, y, r = row
    theta = rng.uniform(0, np.pi)
    v, u = np.ogrid[: image.shape[0], : image.shape[1]]
    a = u - x
    b = v - y
    dx = a * np.cos(theta) + b * np.sin(theta)
    dy = b * np.cos(theta) - a * np.sin(theta)
    offset = rng.uniform(-0.25, 0.25) * r
    width = rng.uniform(0.35, 0.8) * r
    inside = a * a + b * b < r * r
    straight = (abs(dy - offset) < width / 2) & inside
    curved = (abs(dy - offset + 0.16 * dx * dx / r) < width / 2) & inside
    patch = blob(image.shape[:2], row, rng)
    for name, mask, color in [
        ("straight", straight, 230),
        ("curved", curved, 230),
        ("tinted", straight, np.float32([180, 200, 230])),
        ("compact", patch, 230),
    ]:
        alpha = cv.GaussianBlur(mask.astype("f"), (5, 5), 0.9)[..., None] * 0.15
        yield name, np.rint(image * (1 - alpha) + color * alpha).astype("B"), mask


def check(root, baseline, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    result = []
    rng = np.random.default_rng(132)
    for fit in discover(train, val, seed, surface=Comparison):
        if fit is None:
            continue
        inventory, foreground, models = fit
        synth = {}
        for key in sorted(baseline["counts"]):
            if not key.startswith("good/"):
                continue
            image = read(root / "test" / (key + ".png"))
            found = inventory.components(image)
            if found is None:
                continue
            row = found[0][rng.integers(len(found[0]))]
            for name, modified, truth in variants(image, row, rng):
                synth.setdefault(name, {})[key] = measure(
                    modified, truth, foreground, models
                )
        result.append(
            {"synthetic": synth, "models": {k: m.report() for k, m in models.items()}}
        )
    return result


if __name__ == "__main__":
    main(check, __doc__)
