import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_truncation import Direction, examples, logits
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    valid = load_normals(root / "validation/good")
    model = Direction.learn(load_normals(root / "train/good"), valid)
    if model is None:
        return None
    x = examples(model.review, valid)
    accuracy = [
        [int((logits(net, x[:, i]) * (1 - 2 * i) > 0).sum()) for i in range(2)]
        for net in model.models
    ]
    rows = {}
    paths = sorted((root / "test").glob("*/*.png"))
    for path in paths:
        im = read(path)
        result = model.propose(im)
        if result is None:
            continue
        votes, masks = result
        truth = (
            np.zeros(im.shape[:2], bool)
            if path.parent.name == "good"
            else load_mask(root, path.parent.name, path, im.shape[:2])
        )
        rows[path.parent.name + "/" + path.stem] = [
            votes.tolist(),
            [score(mask, truth) for mask in masks],
        ]
    return len(paths), len(x), accuracy, model.offsets.tolist(), rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False))
