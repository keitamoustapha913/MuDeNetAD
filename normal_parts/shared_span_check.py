import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_span import Span, discover
from .warning_cache import score


def run(root, seed):
    train = load_normals(root / "train/good")
    model = (
        Span.learn(train, load_normals(root / "validation/good"), seed)
        if discover(train)
        else None
    )
    if model is None:
        return root.name, seed, None
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        proposals = {
            k: model.predict(im, k)
            for k in ("spacing", "position", "shuffle", "normal", "margin", "hidden")
        }
        group = path.parent.name
        truth = (
            load_mask(root, group, path, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[group + "/" + path.stem] = [
            int(truth.sum()),
            {
                k: [event, *score(m, truth)[1:]]
                for k, (m, event) in proposals.items()
                if m.any()
            },
        ]
    return (
        root.name,
        seed,
        [
            model.threshold,
            model.min_gap,
            model.range,
            model.limits,
            {k: v.selected.tolist() for k, v in model.nets.items()},
            rows,
        ],
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for r in sys.argv[2:]:
        print(
            json.dumps(
                run(Path(r), int(sys.argv[1])), allow_nan=False, separators=(",", ":")
            ),
            flush=True,
        )
