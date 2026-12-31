"""Measure coverage of recurring parts in validation views excluded from support fitting."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts import mobile_counts as mobile
from normal_parts import mobile_spectrum as spectrum
from normal_parts.data import load_normals
from normal_parts.live_mobile import gray
from travel_planes import Hull
from travel_support import discover
from vacant_area import interior
from vacant_controls import teacher


def check(root):
    images = load_normals(root / "train/good")
    rows = discover(images)
    small = np.stack([mobile.gray_image(im) for im in images])
    spec = mobile.discover(small[:64])
    level = spectrum.discover(small, spec)[0]
    models = {s: Hull.learn(rows, s) for s in (42, 7)}
    result = []
    for im in load_normals(root / "validation/good"):
        mask = interior(gray(im))
        observed = teacher(mobile.gray_image(im), spec, level)
        target = mask & (cv.resize(observed.astype("f"), mask.shape[::-1]) > 0.5)
        result.append(
            [
                int(mask.sum()),
                int(target.sum()),
                {
                    s: {
                        k: [int(m.sum()), int((target & m).sum())]
                        for k, m in model.maps(im).items()
                    }
                    for s, model in models.items()
                },
            ]
        )
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
