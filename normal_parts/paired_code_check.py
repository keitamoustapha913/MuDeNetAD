"""Compare vacancy alone with its pixel union with learned component conflicts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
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
    control = PairedCode.learn(train, val, rows, seed, shuffle=True)
    result = {
        "links": list(code.networks),
        "control": list(control.networks),
        "evidence": code.evidence,
        "shuffled": control.evidence,
        "images": {},
    }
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
            mask, _ = scan.masks(
                image, {"spatial": limit}, offset=frame.estimate(image)
            )["spatial"]
            combined = mask.copy()
            conflicts = code.conflicts(image, row)
            for j, point in conflicts.items():
                combined |= vacancy.project(image.shape[:2], point, vacancy.masks[j])
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros_like(mask)
            )
            result["images"][group + "/" + path.stem] = [
                int(truth.sum()),
                int((mask & truth).sum()),
                int(mask.sum()),
                int((combined & truth).sum()),
                int(combined.sum()),
                list(conflicts),
            ]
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
