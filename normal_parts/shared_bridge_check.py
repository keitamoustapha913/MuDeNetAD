"""Record visible path predictions for missing and conflicting links."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_bridge import Bridge
from .shared_span import Span
from .warning_cache import score


def run(root, seed):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    span = Span.learn(train, valid, seed)
    bridge = Bridge(span, train, seed)
    rows = {}
    for p in sorted((root / "test").glob("*/*.png")):
        image = read(p)
        prior, event = span.predict(image)
        if event not in ("conflict", "absent"):
            continue
        options = bridge.options(image)
        group = p.parent.name
        truth = (
            load_mask(root, group, p, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        rows[group + "/" + p.stem] = [
            event,
            score(prior, truth),
            {k: [w, c, *score(v, truth)[1:]] for k, (w, c, v) in options.items()},
        ]
    return root.name, seed, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[2]), int(sys.argv[1])), separators=(",", ":")))
