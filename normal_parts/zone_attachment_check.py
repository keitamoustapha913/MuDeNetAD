"""Measure whether a learned attachment follows visible material on normal views."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .zone_attachment import ZoneAttachment, examples
from .zone_surface import components, windows


def check(root, report):
    images = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    regions = windows(report["regions"], images[0].shape[:2])
    train, _ = components(images[::3], regions)
    extent = SimpleNamespace(
        regions=regions,
        typical=float(np.median([m.sum() for _, _, m, _ in train]))
        * (regions[0][2] / 112) ** 2,
    )
    model = ZoneAttachment.learn(images, validation, extent, report["seed"])
    if model is None:
        raise ValueError("No consistent attachments in the supplied regions")
    body, _ = components(validation, regions)
    scores = []
    for row in body:
        valid = examples([row])
        if not valid:
            continue
        image, core, tail = valid[0]
        erased = image.copy()
        remove = cv.dilate(np.uint8(tail), np.ones((5, 5), "uint8")) > 0
        erased[remove] = row[1][remove]
        scores.append([model.proposal(im, core)[0] for im in (image, erased)])
    intact, erased = np.asarray(scores).T
    return {
        "seed": report["seed"],
        "validation_count": len(scores),
        "limit": model.limit,
        "intact_accepted": int(np.sum(intact >= model.limit)),
        "erased_accepted": int(np.sum(erased >= model.limit)),
        "score_decreased": int(np.sum(intact > erased)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(
        json.dumps(
            check(args.root, json.loads(args.report.read_text())),
            indent=2,
            allow_nan=False,
        )
    )
