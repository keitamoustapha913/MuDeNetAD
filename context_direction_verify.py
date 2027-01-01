"""Check the component proposals against the earlier batch experiments."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells_check import annotations
from context_direction_review import DirectionReview
from moving_evidence_audit import load
from normal_parts.data import read
from normal_parts.warning_cache import score


def verify(root):
    train, valid = [
        np.stack([read(p, 320) for p in sorted((root / group / "good").glob("*.png"))])
        for group in ("train", "validation")
    ]
    model = DirectionReview(train, valid)
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    predictions = {s: [{}, {}] for s in model.models}
    for path in paths:
        proposals = model.candidates(read(path, 320), shape)
        truth = annotations(root, [path])[0]
        for s, masks in proposals.items():
            for out, m in zip(predictions[s], masks, strict=True):
                if m is not None and m.any():
                    out[path.parent.name + "/" + path.stem] = score(m, truth)
    [tail] = load("context_direction_tail.txt")
    for s, rows in predictions.items():
        [curve] = load(f"context_curve_{s}.txt")
        if rows != [tail[2][str(s)][2][-1], curve[-1][1]]:
            raise ValueError(f"Unexpected proposals at seed {s}")
        print(s, len(paths), "matched")


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    verify(Path(sys.argv[1]))
