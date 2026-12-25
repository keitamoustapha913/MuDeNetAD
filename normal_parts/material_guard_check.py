"""Refit normal inventories and check full-region alarms before surface fallback."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .material_guard import inspect
from .origin_inventory import OriginInventory


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model, _ = OriginInventory.learn(train, val, seed)
    result = {"limit": float(model.inventory.net.limit), "images": {}}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            mask = model.predict(image, np.zeros(image.shape[:2], bool))
            event = inspect(model, image, mask)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )

            def stats(m, truth=truth):
                return [int((m & truth).sum()), int(m.sum())]

            info = None
            if event is not None:
                complete, confidence, count, residual, missing = event
                info = [
                    complete,
                    confidence,
                    count,
                    stats(residual),
                    stats(residual | missing) if missing is not None else None,
                ]
            result["images"][group + "/" + path.stem] = [
                int(truth.sum()),
                stats(mask),
                info,
            ]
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
