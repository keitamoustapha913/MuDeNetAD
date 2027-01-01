"""Measure localization separately from healthy count stability."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_occurrences as occ
from .data import read
from .shared_pigment_report import recount


def evaluate(paths, a, pts, n, k, c, centers):
    rows = []
    for path, s, xy in zip(paths, c, centers, strict=True):
        shape = read(path).shape[:2]
        mask = occ.outline(a, pts, n, k, s, xy, shape)
        label = path.parent.name
        gt = (
            load_mask(path.parents[2], label, path, shape)
            if label != "good"
            else np.zeros(shape, bool)
        )
        rows.append((label, gt.sum(), (mask & gt).sum(), mask.sum()))
    return recount(rows)


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    for root in roots:
        train = sorted((root / "train/good").glob("*.png"))[:96]
        valid = sorted((root / "validation/good").glob("*.png"))
        x = occ.gray(train)
        v = occ.gray(valid)
        _, w, n = occ.discover(x)
        k = w.shape[-1]
        paths = sorted((root / "test").glob("*/*.png"))
        for seed in [0, 42, 7]:
            if seed:
                net = occ.train(x, w, n, seed)
                a, pts = occ.scan(x, net, k)
                b, _ = occ.scan(v, net, k)
            else:
                a, pts = occ.raw(x, w)
                b, _ = occ.raw(v, w)
            prefix = f"{root.name} {seed} {n}"
            if not occ.stable(a, b, n):
                yield f"{prefix} inactive"
                continue
            test = occ.gray(paths)
            c, centers = occ.scan(test, net, k) if seed else occ.raw(test, w)
            yield f"{prefix} coarse " + evaluate(paths, a, pts, n, k, c, centers)
            if seed:
                aa, pp = occ.fine(occ.gray(train, 2), net, k)
                cc, xy = occ.fine(occ.gray(paths, 2), net, k)
                yield f"{prefix} fine " + evaluate(paths, aa, pp, n, k, cc, xy)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, *paths = sys.argv[1:]
    result = []
    for line in run(list(map(Path, paths))):
        print(line, flush=True)
        result.append(line)
    file = Path("shared_occurrences_localization.txt")
    text = "\n".join(result) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
