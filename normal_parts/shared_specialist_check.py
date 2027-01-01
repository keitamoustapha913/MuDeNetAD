"""Fit on healthy arrays, then verify every candidate on every enabled product."""

import base64
import gzip
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_specialist import Specialist
from .shared_surplus_report import selected
from .warning_cache import score


def verify(seed, roots):
    base = selected(seed)
    if len(roots) != len(base) or {p.name for p in roots} != base.keys():
        raise ValueError("Provide each product once")
    enabled = set()
    for root in roots:
        model = Specialist.learn(
            load_normals(root / "train/good"),
            load_normals(root / "validation/good"),
            seed,
        )
        if model is None:
            print(seed, root.name, "inactive", flush=True)
            continue
        p, s, expected = json.loads(
            gzip.decompress(
                base64.b64decode(Path(f"shared_specialist_{seed}.txt").read_bytes())
            )
        )
        if seed != s or p not in base or expected.keys() != base[p].keys():
            raise ValueError("Wrong archive")
        if p != root.name:
            raise ValueError(f"Eligibility changed on {root}")
        enabled.add(p)
        for path in sorted((root / "test").glob("*/*.png")):
            image = read(path)
            opts = dict(model.options(image))
            g = path.parent.name
            k = g + "/" + path.stem
            truth = (
                load_mask(root, g, path, image.shape[:2])
                if g != "good"
                else np.zeros(image.shape[:2], bool)
            )
            if int(truth.sum()) != base[p][k][0] or expected.pop(k) != {
                key: score(m, truth)[1:] for key, m in opts.items()
            }:
                raise ValueError(f"Changed counts on {k}")
        if expected:
            raise ValueError("Missing test images")
        print(seed, p, len(base[p]), flush=True)

    if len(enabled) != 1:
        raise ValueError("Expected one eligible product")


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    verify(int(sys.argv[1]), list(map(Path, sys.argv[2:])))
