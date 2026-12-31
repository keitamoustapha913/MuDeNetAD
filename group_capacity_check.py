"""Compare shape capacity only. Never pass diagnostic selections to a detector."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dense_compatibility import cells
from group_capacity import evaluate
from localization_metrics import load_mask
from moving_groups import Appearance
from normal_parts.data import read


def check(root):
    train = np.stack(
        [cells(read(p)) for p in sorted((root / "train/good").glob("*.png"))]
    )
    models = []
    for seed in [42, 7]:
        net = Appearance.fit(train, seed)
        models.append((net, net.assign(train).mean(0).argmax(-1)))
    out = {}
    for group in ["logical_anomalies", "structural_anomalies"]:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            data = cells(image)
            partitions = [(net.assign(data).argmax(-1), fixed) for net, fixed in models]
            truth = load_mask(root, group, path, image.shape[:2])
            out[group + "/" + path.stem] = [
                [evaluate(labels, truth) for labels in pair] for pair in partitions
            ]
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
