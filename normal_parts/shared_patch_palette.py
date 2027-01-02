"""Learn the extent of unfamiliar surface colors without fixed component positions."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from .data import read
from .shared_dense_scale import frame
from .shared_patch_extent import fit, pools, transfer
from .shared_patch_extent_report import evaluate_maps


def indices(image, b):
    # Quantize only after widening to avoid uint8 overflow.
    return tuple((image.astype(np.int32) * b // 256).transpose(2, 0, 1))


def tiles(shape, side):
    h, w = shape
    return (np.arange(h)[:, None] * side // h) * side + np.arange(w) * side // w


@dataclass
class Palette:
    rgb: np.ndarray
    local: np.ndarray
    chroma: np.ndarray
    grid: np.ndarray

    @classmethod
    def learn(cls, images, side=4):
        grid = tiles(images[0].shape[:2], side)
        rgb = np.ones((64,) * 3, bool)
        local = np.ones((side**2, 32, 32, 32), bool)
        chroma = np.ones((256, 256), bool)
        for im in images:
            rgb[indices(im, 64)] = False
            local[(grid, *indices(im, 32))] = False
            _, cr, cb = cv.split(cv.cvtColor(im, cv.COLOR_BGR2YCrCb))
            chroma[cr, cb] = False

        def dist(x):
            return distance_transform_edt(x).astype("f")

        return cls(
            dist(rgb) * 4, np.stack([dist(x) for x in local]) * 8, dist(chroma), grid
        )

    def fields(self, image):
        _, cr, cb = cv.split(cv.cvtColor(image, cv.COLOR_BGR2YCrCb))
        return (
            self.rgb[indices(image, 64)],
            self.local[(self.grid, *indices(image, 32))],
            self.chroma[cr, cb],
        )

    def features(self, image):
        return np.log1p(np.dstack([pools(x) for x in self.fields(image)]))


def tint(image, mask, rng):
    shift = rng.normal(size=3)
    shift *= rng.uniform(12, 120) / max(np.linalg.norm(shift), 1e-6)
    return np.where(
        mask[..., None] > 0, (image + shift).clip(0, 255).astype("B"), image
    )


def examples(ref, images):
    rng = np.random.default_rng(42)
    rows = []
    moved = []
    for i, im in enumerate(images):
        donor, mask = transfer(im, images[(i + 1) % len(images)], rng)
        x = ref.features(tint(im, mask, rng)).reshape(-1, 12)
        y = mask.ravel()
        ids = np.concatenate([rng.choice(np.flatnonzero(y == v), 256) for v in (0, 1)])
        rows.append(np.column_stack((x[ids], y[ids])))
        other = ref.features(donor).reshape(-1, 12)
        moved.append(np.column_stack((other[ids], y[ids])))
    return np.vstack(rows), np.vstack(moved)


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    if len(paths) < 288:
        raise ValueError("Need 288 healthy training photos")
    images = [frame(read(p), 160) for p in paths[:288]]
    ref = Palette.learn(images[:192])
    return ref, *examples(ref, images[192:])


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    refs, groups, moved = zip(*(collect(r) for r in roots), strict=True)
    shared = {f"shared_{s}": fit(groups, s) for s in (42, 7)}
    shared.update({f"moved_{s}": fit(moved, s) for s in (42, 7)})
    for i, root in enumerate(roots):
        other = groups[:i] + groups[i + 1 :]
        models = {**shared, **{f"excluded_{s}": fit(other, s) for s in (42, 7)}}
        yield from evaluate(root, refs[i], models)


def evaluate(root, ref, models):
    controls = ["rgb", "tile", "chroma"]

    weighted = [
        name.replace("shared_", "weighted_")
        for name in models
        if name.startswith("shared_")
    ]

    def fields(im):
        x = ref.features(frame(im, 160))
        for i, name in enumerate(controls):
            yield name, np.expm1(x[:, :, 4 * i + 1])
        for name, model in models.items():
            score = model(x)
            yield name, score
            if name.startswith("shared_"):
                yield name.replace("shared_", "weighted_"), weight(x, score)

    yield from evaluate_maps(
        root, [*controls, *models, *weighted], fields, set(controls + weighted)
    )


def weight(features, score):
    """Use neural evidence to reweight direct color distance before calibration."""
    return np.expm1(features[..., 1]) * np.logaddexp(0, score)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
