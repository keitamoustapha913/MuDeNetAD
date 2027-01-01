"""Refit with local brightness moments alone and check previously empty masks."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .shared_amount import ext, features, lc, mass, netfit, training, width
from .shared_mate_report import selected


def control(root):
    images = load_normals(root / "train/good")[::3]
    rows = [ext.proposals(im) for im in images]
    sizes = lc.discover_sizes(rows)
    _, span = width(
        [ext.crops(im, r, min(sizes)) for im, r in zip(images, rows, strict=True)],
        sizes,
    )
    x, y = training(images, rows, sizes, span)
    nets = {s: netfit(x[..., :2], y, s) for s in (42, 7)}
    valid = load_normals(root / "validation/good")
    for s, net in nets.items():

        def amount(im, model=net):
            return mass(model, features(im, span)[..., :2])

        limit = min(map(amount, valid))
        base = selected(s)[root.name]
        changes = [
            k
            for k, (_, _, a) in base.items()
            if not a and amount(read(root / "test" / (k + ".png"))) < limit
        ]
        print(s, limit, changes, flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    control(Path(sys.argv[1]))
