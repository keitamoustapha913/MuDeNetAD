"""Refit normal patch regions and count whole and visible exchange masks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .adaptive_origin import AdaptiveOrigin
from .data import load_normals, read
from .material_exchange import MaterialExchange


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    origin, _ = AdaptiveOrigin.learn(train, val, seed)
    model = MaterialExchange.learn(origin, train, val, seed)
    result = {
        "limits": np.column_stack((model.limits, model.typical)).tolist(),
        "pairs": model.pairs,
        "images": {},
    }
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            candidates = model.candidates(image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            options = {}
            for i, (scores, limits, mass, masks) in enumerate(candidates.values()):
                if (scores > limits[:3]).any() or scores[0] > 0:
                    options[i] = [
                        scores.tolist(),
                        mass.tolist(),
                        {
                            k: [int((v & truth).sum()), int(v.sum())]
                            for k, v in masks.items()
                        },
                    ]
            result["images"][group + "/" + path.stem] = [int(truth.sum()), options]
    return result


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
