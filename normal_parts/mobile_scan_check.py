"""Fit the spatial scan or its mobile fallback and recount logical masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .mobile_scan import fit_scan
from .role_vacancy_check import GROUPS


def check(root, seed, *, rows=None, replay=False):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if rows is None:
        detector = learn_landmarks(train, seed, refine=True)
        if detector is None:
            return {"route": "abstain", "images": {}}

        def locate(im):
            return np.column_stack(detector.locate(im))

        rows = {
            "radius": getattr(detector, "radius", 3),
            "train": np.stack([locate(im) for im in train]),
            "val": np.stack([locate(im) for im in val]),
        }
    route, model = fit_scan(train, val, rows, seed)
    mobile = route == "mobile"
    if model is None:
        return {"route": "abstain", "images": {}}
    images = {}
    for group in GROUPS:
        for index, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            image = read(path)
            row = rows[group][index] if group in rows else locate(image)
            output = model.masks(image, row)
            if not mobile:
                output = {"path": output["path"]}
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            item = {"area": truth.size, "truth": int(truth.sum())}
            for key, mask in output.items():
                if replay:
                    ok, raw = cv.imencode(".png", np.uint8(mask) * 255)
                    if not ok:
                        raise ValueError("PNG encoding failed")
                    binary = cv.imdecode(raw, cv.IMREAD_GRAYSCALE)
                    item[key] = [
                        cv.countNonZero(cv.bitwise_and(binary, np.uint8(truth))),
                        cv.countNonZero(binary),
                    ]
                else:
                    item[key] = [int((mask & truth).sum()), int(mask.sum())]
            images[group + "/" + path.stem] = item
    return {
        "route": route,
        "images": images,
        "lengths": model.length.evidence if mobile and model.length else {},
        "types": model.types.validation if mobile and model.types else {},
        "limits": model.limits.tolist() if mobile else [],
        "index": model.index if mobile else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            {
                r.name: {str(s): check(r, s, replay=args.replay) for s in (42, 7)}
                for r in args.roots
            },
            allow_nan=False,
            separators=(",", ":"),
        )
    )
