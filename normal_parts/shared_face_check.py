"""Compare registered part predictions with the preceding span fit."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_face import Faces
from .shared_span import Span
from .warning_cache import score


def run(root, seed):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    span = Span.learn(train, valid, seed)
    if span is None:
        return root.name, seed, None
    faces = Faces(span, train, valid, seed)
    rows = {}
    for p in sorted((root / "test").glob("*/*.png")):
        image = read(p)
        prior, event = span.predict(image)
        opts = faces.options(image)
        group = p.parent.name
        truth = (
            load_mask(root, group, p, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        rows[group + "/" + p.stem] = [
            event,
            score(prior, truth),
            {k: score(v, truth)[1:] for k, v in opts.items()},
        ]
    return root.name, seed, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[2:]:
        print(
            json.dumps(run(Path(root), int(sys.argv[1])), separators=(",", ":")),
            flush=True,
        )
