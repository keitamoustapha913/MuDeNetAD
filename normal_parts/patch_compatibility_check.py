"""Evaluate neural patch compatibility on all test photographs."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .patch_compatibility import LocalCompatibility


def run(root, seed, *, jitter=0):
    model = LocalCompatibility.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        jitter=jitter,
    )
    rows = {
        k: {"limits": net.limits, "images": {}}
        for k, net in (("local", model), ("global", model.model))
    }
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            field = model.model.field(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            for mode, net in (("local", model), ("global", model.model)):
                masks = net.project(field, im.shape[:2])
                rows[mode]["images"][group + "/" + path.stem] = [
                    int(truth.sum()),
                    {
                        k: [int((m & truth).sum()), int(m.sum())]
                        for k, m in masks.items()
                        if m.any()
                    },
                ]
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, root, out = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    for mode, data in run(
        root, seed, jitter=3 if "--jitter" in sys.argv[4:] else 0
    ).items():
        (out / f"{seed}-{root.name}-{mode}.json").write_text(
            json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
        )
