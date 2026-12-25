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


def run(
    root,
    seed,
    *,
    exchange=False,
    guard=False,
    registered=False,
    detail=False,
    erasure=False,
):
    from .partial_erasure import ErasureFallback
    from .stable_detail import DetailFallback

    detail = detail or erasure
    registered = registered or detail
    exchange = exchange or guard
    from .material_exchange import ExchangeDetector
    from .variant_residual import RegisteredFallback

    cls = (
        ErasureFallback
        if erasure
        else DetailFallback
        if detail
        else RegisteredFallback
        if registered
        else ExchangeDetector
        if exchange
        else BodyAwareComposition
    )
    model = cls.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    base = model.prior.prior if erasure else model
    registered_model = base.prior.prior if detail else base
    original = registered_model.prior if registered else model
    route = (
        original.prior if exchange or registered else original
    ).joint.composition.route
    print(root.name, seed, route, file=sys.stderr, flush=True)
    images = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            mask = (
                model.predict(image, guard=True)
                if guard and not registered
                else model.predict(image)
            )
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
    result = {"route": route, "images": images}
    if registered:
        result["support"] = registered_model.support
        result["active"] = registered_model.residual is not None
    return result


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
                erasure="--erasure" in sys.argv[3:],
                detail="--detail" in sys.argv[3:],
                registered="--registered" in sys.argv[3:],
            ),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
