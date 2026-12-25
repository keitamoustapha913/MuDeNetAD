"""Recount replacement masks for a validated component-context relationship."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .paired_code import PairedCode
from .partial_context import PartialContext
from .role_vacancy_check import GROUPS


def check(root, seed, *, rows=None, replay=False):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if rows is None:
        detector = learn_landmarks(train, seed, refine=True)
        if detector is None:
            return {"links": [], "images": {}}

        def locate(image):
            return np.column_stack(detector.locate(image))

        rows = {
            "radius": getattr(detector, "radius", 3),
            "train": np.stack([locate(im) for im in train]),
            "val": np.stack([locate(im) for im in val]),
        }
    code = PairedCode.learn(train, val, rows, seed)
    result = {"links": sorted(code.networks), "images": {}}
    model = PartialContext.learn(code, train, val, rows, seed)
    if model is None:
        return result
    result.update(
        size=model.field.links[model.role].size,
        patch_limit=model.patch.limit,
        context_limit=model.context.limit,
    )
    pattern = model.pattern
    if pattern:
        result["visibility"] = pattern.visibility
        result["pattern"] = [pattern.distance, pattern.quality, pattern.variation]
    boundary = model.boundary
    if boundary:
        result["boundary"] = [
            boundary.axis,
            boundary.position,
            boundary.anchor,
            boundary.tolerance,
        ]
    if model.exchange:
        result["bounds"] = [
            v.tolist()
            for v in (
                model.exchange.starts,
                model.exchange.ends,
                model.exchange.low,
                model.exchange.high,
            )
        ]
    for group in GROUPS:
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            image = read(path)
            row = rows[group][i] if group in rows else locate(image)
            output = model.proposals(image, row)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            item = {"truth": int(truth.sum()), "area": truth.size}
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
            result["images"][group + "/" + path.stem] = item
    return result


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
            separators=(",", ":"),
            allow_nan=False,
        )
    )
