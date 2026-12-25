"""Measure extra context pixels on conflict images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .code_pixels import CodePixels
from .context_absence import ContextAbsence
from .data import load_normals, read
from .paired_code import PairedCode
from .position_frame import FramePolicy
from .role_scan import RoleScan
from .role_vacancy_check import GROUPS, detect
from .vacancy import Vacancy


def check(root, seed, rows=None, *, absence=False, outside=False):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if rows is None:
        rows = detect(train, root, seed)
    code = PairedCode.learn(train, val, rows, seed)
    pixels = CodePixels.learn(code, train, val, rows, seed)
    result = {
        "links": list(code.networks),
        "evidence": code.evidence,
        "images": {},
    }
    if pixels is None:
        return result
    if absence:
        missing = ContextAbsence.learn(
            pixels, train, val, rows["train"][:, :-1, :2] if outside else None
        )
        result["region"] = int(missing.region.sum())
        result["limit"] = missing.limit
    vacancy = Vacancy.learn(
        train, val, rows["train"], rows["val"], float(rows["radius"]), seed
    )
    if vacancy is None:
        return result
    if absence:
        result["threshold"] = vacancy.threshold
        result["scores"] = {}
    scan = RoleScan.fit(vacancy, train, rows["train"], seed)
    frame = FramePolicy.fit(train, val, seed, ridge=scan.frame)
    limit = min(
        float(scan.inspect(im, frame.estimate(im))[1]["spatial"].min()) for im in val
    )
    for group in GROUPS:
        for path, row in zip(
            sorted((root / "test" / group).glob("*.png")), rows[group], strict=True
        ):
            image = read(path)
            conflicts = code.conflicts(image, row)
            if absence:
                empty = missing.predict(image)
                if not empty.any():
                    continue
            elif not conflicts:
                continue
            mask, _ = scan.masks(
                image, {"spatial": limit}, offset=frame.estimate(image)
            )["spatial"]
            combined = mask.copy()

            for j, point in conflicts.items():
                combined |= vacancy.project(image.shape[:2], point, vacancy.masks[j])
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros_like(mask)
            )
            variants = {"footprint": combined}
            for name, extra in pixels.masks(image, row, conflicts).items():
                variants[name] = combined | extra
            if absence:
                result["scores"][group + "/" + path.stem] = row[:-1, 2].tolist()
                prior = variants["neural"]
                variants = {"neural": prior, "missing": prior | empty}
            result["images"][group + "/" + path.stem] = {
                key: [int((m & truth).sum()), int(m.sum())]
                for key, m in variants.items()
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--absence", action="store_true")
    parser.add_argument("--outside", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                r.name: {
                    str(s): check(
                        r, s, absence=args.absence or args.outside, outside=args.outside
                    )
                    for s in (42, 7)
                }
                for r in args.roots
            },
            allow_nan=False,
        )
    )
