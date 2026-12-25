"""Fit from photographs and count pixels on all three evaluation splits."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .separate_body import BodyAwareComposition


def run(root, seed, *, exchange=False, guard=False):
    exchange = exchange or guard
    from .material_exchange import ExchangeDetector

    cls = ExchangeDetector if exchange else BodyAwareComposition
    model = cls.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    route = (model.prior if exchange else model).joint.composition.route
    print(root.name, seed, route, file=sys.stderr, flush=True)
    images = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            mask = model.predict(image, guard=True) if guard else model.predict(image)
            if mask.shape != image.shape[:2] or mask.dtype != bool:
                raise ValueError("Invalid prediction")
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros_like(mask)
            )
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                int((mask & truth).sum()),
                int(mask.sum()),
            ]
    return {"route": route, "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(
                Path(sys.argv[2]),
                int(sys.argv[1]),
                exchange="--exchange" in sys.argv[3:],
                guard="--guard" in sys.argv[3:],
            ),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
