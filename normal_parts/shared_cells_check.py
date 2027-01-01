import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_cells import Cells, discover, tiles
from .shared_dividers import Dividers, profiles
from .warning_cache import score


def run(root):
    train = [read(p) for p in sorted((root / "train/good").glob("*.png"))]
    axes = discover(train)
    if axes is None:
        return [root.name, len(train), None]
    valid = [read(p) for p in sorted((root / "validation/good").glob("*.png"))]
    x, v = [np.concatenate([tiles(im, axes)[0] for im in g]) for g in (train, valid)]
    models = {
        f"{s}_{int(c)}": Cells(axes, x, v, s, c) for s in (42, 7) for c in (False, True)
    }
    models["distance"] = Cells(axes, x, v, None)
    a, b = [np.concatenate([profiles(im, axes)[0] for im in g]) for g in (train, valid)]
    walls = {str(s): Dividers(axes, a, b, s) for s in (42, 7, None)}
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        masks = {k: m.predict(im) for k, m in models.items()}
        extra = {k: m.predict(im) for k, m in walls.items()}
        for s in ("42", "7"):
            masks[s + "_joint"] = masks[s + "_0"] | extra[s]
            masks[s + "_bright"] = masks[s + "_0"] | extra["None"]
        group = path.parent.name
        truth = (
            load_mask(root, group, path, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[group + "/" + path.stem] = [
            int(truth.sum()),
            {k: score(a, truth)[1:] for k, a in masks.items() if a.any()},
        ]
    return [
        root.name,
        len(train),
        [
            [a.tolist() for a in axes],
            {k: [float(m.low), float(m.high)] for k, m in models.items()},
            rows,
            {k: float(m.limit) for k, m in walls.items()},
        ],
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for p in sys.argv[1:]:
        print(
            json.dumps(run(Path(p)), separators=(",", ":"), allow_nan=False), flush=True
        )
