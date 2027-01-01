import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .materials import compartments
from .shared_presence import Mixture
from .warning_cache import score


def run(root):
    train = load_normals(root / "train/good")
    if len(compartments(train)[1]) < 2:
        return [root.name, len(train), None]
    valid = load_normals(root / "validation/good")
    payload = {}
    for seed in (42, 7):
        model = Mixture.learn(train, valid, seed, ("plain", "shuffle", "present"))
        masks = model.masks(train.shape[1:3])
        if np.stack(masks).sum(0).max() > 1:
            raise ValueError("Overlapping regions")
        rows = {}
        for path in sorted((root / "test").glob("*/*.png")):
            im = read(path)
            core, signals = model.evidence(im)
            # Store only the decisions used in the replay at 0.5 and 1.
            bins = {
                k: np.searchsorted([0.5, 1.0], v, side="right").tolist()
                for k, v in signals.items()
            }
            group = path.parent.name
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            rows[group + "/" + path.stem] = [
                int(truth.sum()),
                [score(m, truth)[1:] for m in masks],
                [int(c > 1) for c in core],
                bins,
            ]
        payload[seed] = [
            {k: [r.focus for r in models] for k, models in model.models.items()},
            rows,
        ]
    return [root.name, len(train), payload]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        print(
            json.dumps(run(Path(root)), separators=(",", ":"), allow_nan=False),
            flush=True,
        )
