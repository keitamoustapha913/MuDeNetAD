"""Refit the scale checks and compare changed masks with archived pixel counts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.site_shade import inspect
from normal_parts.site_shade_results import apply, inputs, prior


def check(r, seed):
    torch.set_num_threads(1)
    cv.setNumThreads(1)

    paths = sorted(r.glob("test/*/*.png"))
    photos = [read(p) for p in paths]
    keys = [p.parent.name + "/" + p.stem for p in paths]
    data = inputs()
    old = prior()[str(seed)][0]
    expected = apply(old, data, str(seed))[r.name]

    def placeholder(im, size):
        m = np.zeros(im.shape[:2], bool)
        m.flat[:size] = True
        return m

    base = [placeholder(im, old[r.name][k][2]) for im, k in zip(photos, keys)]
    pred = list(
        inspect(
            load_normals(r / "train/good"),
            load_normals(r / "validation/good"),
            photos,
            base,
            seed,
        )
    )
    for m, o, k, p in zip(pred, base, keys, paths, strict=True):
        if m is o:
            assert expected[k] == old[r.name][k]
        else:
            truth = (
                load_mask(r, p.parent.name, p, m.shape)
                if p.parent.name != "good"
                else np.zeros_like(m)
            )
            print(k, old[r.name][k], expected[k])
            assert expected[k][1:] == [int((truth & m).sum()), int(m.sum())]
    print(len(pred), "matched")


if __name__ == "__main__":
    check(Path(sys.argv[1]), int(sys.argv[2]))
