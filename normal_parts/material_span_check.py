"""Measure additional coverage from the learned pair frame."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .code_pixels import CodePixels
from .context_absence import ContextAbsence
from .data import load_normals, read
from .material_span import MaterialSpan
from .paired_code import PairedCode
from .position_frame import FramePolicy
from .role_scan import RoleScan
from .role_vacancy_check import GROUPS, detect
from .vacancy import Vacancy


def check(root, seed, rows=None):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if rows is None:
        rows = detect(train, root, seed)
    code = PairedCode.learn(train, val, rows, seed)
    result = {"links": list(code.networks), "evidence": code.evidence, "images": {}}
    if len(code.networks) != 2 or len(code.centers) != 2:
        return result
    pixels = CodePixels.learn(code, train, val, rows, seed)
    missing = ContextAbsence.learn(pixels, train, val)
    span = MaterialSpan.learn(code, missing.colors, train, val, rows, seed)
    if span is None:
        return result
    control = MaterialSpan.learn(
        code, missing.colors, train, val, rows, seed, shuffle=True
    )
    result.update(
        bounds=span.bounds,
        width=span.width,
        limit=span.limit,
        agreement=span.evidence,
        control=control.evidence,
    )
    vacancy = Vacancy.learn(
        train, val, rows["train"], rows["val"], float(rows["radius"]), seed
    )
    if vacancy is None:
        return result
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
            observation = span.inspect(image, row, vacancy.threshold)
            if observation is None:
                continue
            kind, extra = observation
            _, hull = span.inspect(image, row, vacancy.threshold, hull=True)
            coarse, _ = scan.masks(
                image, {"spatial": limit}, offset=frame.estimate(image)
            )["spatial"]
            conflicts = code.conflicts(image, row)
            for j, point in conflicts.items():
                coarse |= vacancy.project(image.shape[:2], point, vacancy.masks[j])
            if conflicts:
                coarse |= pixels.masks(image, row, conflicts)["neural"]
            prior = coarse | missing.predict(
                image, visibility=(row[:-1, 2], vacancy.threshold)
            )
            masks = {
                "prior": prior,
                "union": prior | extra,
                "hull": prior | hull,
                "localized": coarse | hull if kind == "missing" else prior | hull,
            }
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else prior & False
            )
            result["images"][group + "/" + path.stem] = {
                "kind": kind,
                **{
                    name: [int((mask & truth).sum()), int(mask.sum())]
                    for name, mask in masks.items()
                },
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: {str(s): check(r, s) for s in (42, 7)} for r in args.roots},
            allow_nan=False,
        )
    )
