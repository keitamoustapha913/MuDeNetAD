"""Reproduce the healthy training and compare with frozen input predictions."""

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
from .shared_opening import Opening
from .shared_outline_color import OutlineReview
from .shared_outline_report import selected
from .warning_cache import score


def measure(root, seed):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    model = OutlineReview.learn(train, valid, seed)
    review = Opening.learn(train, valid, seed)
    if review is None or model.model is None:
        raise ValueError("No mobile route")
    expected = selected(seed)[root.name].copy()
    rows = {}
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        prior = model.predict(im)
        g = p.parent.name
        key = g + "/" + p.stem
        result = {
            k: v
            for k, v in review.options(im, prior).items()
            if not np.array_equal(v, prior)
        }
        truth = load_mask(root, g, p, prior.shape) if g != "good" else prior & False
        if expected.pop(key) != score(prior, truth):
            raise ValueError(f"Prior mismatch {key}")
        rows[key] = {k: score(a, truth)[1:] for k, a in result.items()}
    if expected:
        raise ValueError("Missing predictions")
    return [root.name, seed, rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[2])
    data = measure(Path(sys.argv[1]), seed)
    if "--verify" in sys.argv:
        path = Path(f"shared_opening_{seed}.txt")
        if json.loads(gzip.decompress(base64.b64decode(path.read_bytes()))) != data:
            raise ValueError("Opening mismatch")
        print(seed, len(data[2]))
    else:
        print(
            base64.b64encode(
                gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
            ).decode()
        )
