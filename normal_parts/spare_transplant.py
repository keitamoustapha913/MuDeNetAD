"""Measure strong and weak locator proposals on paired copies of normal parts."""

import hashlib

import cv2 as cv
import numpy as np

from .data import load_normals, read
from .ring_color_check import main
from .spare_component import SpareComponent, disk, segment
from .spare_component_check import fit


def paste(image, patch, mask, xy, scale, opacity):
    half = round((len(patch) - 1) * scale / 2)
    size = (2 * half + 1,) * 2
    source = cv.resize(patch, size)
    support = cv.resize(
        mask.astype("uint8"), size, interpolation=cv.INTER_NEAREST
    ).astype(bool)
    x, y = xy
    window = np.s_[y - half : y + half + 1, x - half : x + half + 1]
    result = image.copy()
    result[window][support] = np.rint(
        source[support] * opacity + image[window][support] * (1 - opacity)
    ).astype("uint8")
    truth = np.zeros(image.shape[:2], bool)
    truth[window] = support
    return result, truth


def check(root, baseline, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    mobile = fit(train, validation, seed)
    model = SpareComponent.learn(mobile, train, validation)
    search = mobile.search
    donors = np.vstack([search.locate(im)[: search.count, :2] for im in validation])
    area = np.zeros(train.shape[1:3], np.uint8)
    cv.fillConvexPoly(area, cv.convexHull(np.rint(donors).astype("i")), 1)
    half = round(1.5 * model.radius)
    positions = np.argwhere(cv.distanceTransform(area, cv.DIST_L2, 5) > half + 1)[
        :, ::-1
    ]
    rng = np.random.default_rng(42)
    digest = hashlib.sha256()
    cases = {}
    for key in sorted(baseline["counts"]):
        if not key.startswith("good/"):
            continue
        image = read(root / "test" / (key + ".png"))
        choices = positions[rng.choice(len(positions), 32, replace=False)]
        size = (2 * half + 1,) * 2
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        xy = min(
            choices,
            key=lambda p: cv.getRectSubPix(gray, size, tuple(map(float, p))).std(),
        )
        i = rng.integers(len(donors))
        patch = cv.getRectSubPix(
            validation[i // search.count], size, tuple(map(float, donors[i]))
        )
        mask = segment(
            patch, disk(size, (half, half), 1.25 * model.radius), model.bright
        )
        for scale in (1.0, 0.75):
            for opacity in (1.0, 0.5):
                edited, truth = paste(image, patch, mask, xy, scale, opacity)
                digest.update(edited)
                digest.update(truth)
                peaks = mobile.locate(edited)
                strong = peaks[-1, 2] >= model.ceiling
                close = (
                    np.linalg.norm(peaks[:, :2] - xy, axis=1).min()
                    <= scale * model.radius
                )
                weak = model.predict(edited, peaks)
                rows = cases.setdefault(f"{scale:g}/{opacity:g}", {})
                rows[key] = [
                    bool(strong),
                    bool(close),
                    int((weak & truth).sum()) if weak is not None else 0,
                    int(weak.sum()) if weak is not None else 0,
                    int(truth.sum()),
                ]
    return {"sha256": digest.hexdigest(), "cases": cases}


if __name__ == "__main__":
    main(check, __doc__)
