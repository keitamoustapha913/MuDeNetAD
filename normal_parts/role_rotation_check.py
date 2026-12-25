"""Measure rotated region evidence on freshly learned landmarks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .role_rotation import Rotation


def run(root, seed, *, masked=False, search=False):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    model = Rotation.learn(detector, train, val, seed, masked=masked, search=search)
    if model is None:
        raise ValueError("No stable region")
    print(model.centers, model.bounds, model.limits, flush=True)
    data = {"limits": model.limits.tolist(), "images": {}}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            proposals = model.proposals(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            data["images"][group + "/" + path.stem] = [
                int(truth.sum()),
                {
                    k: [
                        row,
                        *[
                            [int((m & truth).sum()), int(m.sum())]
                            for m in (base, union)
                        ],
                    ]
                    for k, (row, base, union) in proposals.items()
                },
            ]
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, root, out = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    data = run(
        root, seed, masked="--masked" in sys.argv[4:], search="--search" in sys.argv[4:]
    )
    with lzma.open(out / f"{seed}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
