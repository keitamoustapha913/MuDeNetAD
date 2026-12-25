"""Refit landmarks and compare intact and partially hidden training examples."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .hidden_anchor import HiddenAnchor


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)

    def locate(im):
        return np.column_stack(detector.locate(im))

    rows = np.stack([locate(im) for im in train])
    held = np.stack([locate(im) for im in val])
    minimum = float(held[:, -2, 2].min())
    models = {
        name: HiddenAnchor.learn(
            train,
            val,
            rows,
            held,
            float(getattr(detector, "radius", 3)),
            seed,
            erase=name == "hidden",
        )
        for name in ("hidden", "intact")
    }
    limits = {k: [m.low, m.high] for k, m in models.items()}
    print(seed, limits, file=sys.stderr, flush=True)
    images = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            row = locate(image)
            output = {}
            if row[-2, 2] < minimum:
                for name, model in models.items():
                    output[name] = model.inspect(image, row)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                float(row[-2, 2]),
                {
                    k: [score, int((mask & truth).sum()), int(mask.sum())]
                    for k, (score, mask) in output.items()
                },
            ]
    return {"minimum": minimum, "limits": limits, "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(Path(sys.argv[2]), int(sys.argv[1])),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
