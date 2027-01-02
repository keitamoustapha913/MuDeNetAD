"""Measure line recurrence filtering on the mobile inventory route."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_aperture import opening
from .shared_dense_lines import compare, extract
from .shared_dense_silhouette_report import report
from .shared_palette_refine_report import load_prior, unpack
from .shared_rimloss import Footprint


def prepare(root):
    train = list(map(read, sorted(root.glob("train/good/*.png"))[:96]))
    valid = list(map(read, sorted(root.glob("validation/good/*.png"))))
    test = sorted(root.glob("test/*/*.png"))
    fp = Footprint.learn(train, valid)
    if fp is None:
        raise ValueError("Missing stable footprint")
    region = fp.depth > 0
    holes = [opening(im, region) for im in train]
    diameters = [2 * h.radius for h in holes if h is not None]
    if not diameters:
        raise ValueError("No healthy openings to estimate scale")
    width = round(np.median(diameters))
    depth = cv.distanceTransform(region.astype("B"), cv.DIST_L2, 5)
    rows = list(extract(train + valid, depth, width))
    rows.extend(extract(map(read, test), depth, width))

    return train, valid, test, width, depth, rows


def evaluate(root, archives, extension=None):
    train, valid, test, width, depth, rows = prepare(root)
    review = extension(train, valid, test, width, depth) if extension else None

    def gray(i):
        return cv.cvtColor(read(test[i]), cv.COLOR_BGR2GRAY)

    for seed, path in archives:
        archive = load_prior(path)
        prior = [
            unpack(archive[root.name, seed, str(p.relative_to(root))], depth.shape)
            for p in test
        ]
        masks = {"prior": prior}
        for name, limit, changed, out in compare(
            rows, len(train), len(train) + len(valid), width, prior, gray, seed
        ):
            if review is None:
                yield f"{root.name} {seed} {name} width {width} limit {limit:.4f} replaced {changed}"
            masks[name] = out
        if review is not None:
            yield from review(root, seed, masks["learned"])
        else:
            yield from report(root, seed, test, masks)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    archives = [
        (int(seed), path)
        for seed, path in zip(sys.argv[2::2], sys.argv[3::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives):
        print(line, flush=True)
