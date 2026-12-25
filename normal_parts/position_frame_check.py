"""Measure frame displacement and the resulting vacancy masks on the same images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .position_frame import FramePolicy, alternatives
from .role_camera_check import translate
from .role_scan import RoleScan
from .role_vacancy_check import GROUPS, detect, translate_mask
from .vacancy import Vacancy


def calibrate(images, rows, policy, scan):
    limits = {"original": {}, "shifted": {}}
    if scan is None:
        return limits
    for image, delta in zip(images, rows["val_delta"], strict=True):
        for condition, im in (
            ("original", image),
            ("shifted", translate(image, delta)),
        ):
            cache = {}
            for name, offset in alternatives(im, policy.ridge, policy.learned).items():
                if tuple(offset) not in cache:
                    cache[tuple(offset)] = float(
                        scan.inspect(im, offset)[1]["spatial"].min()
                    )
                current = limits[condition]
                current[name] = min(current.get(name, np.inf), cache[tuple(offset)])
    return limits


def check(root, seed, rows=None):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if rows is None:
        rows = detect(train, root, seed)
    vacancy = Vacancy.learn(
        train, val, rows["train"], rows["val"], float(rows["radius"]), seed
    )
    scan = (
        None if vacancy is None else RoleScan.fit(vacancy, train, rows["train"], seed)
    )
    policy = FramePolicy.fit(
        train, val, seed, ridge=scan.frame if scan is not None else None
    )
    limits = calibrate(val, rows, policy, scan)
    result = {
        "validation": policy.errors,
        "selected": policy.selected,
        "limits": limits,
        "images": {},
    }
    for group in GROUPS:
        paths = sorted((root / "test" / group).glob("*.png"))
        for path, delta in zip(paths, rows[group + "_delta"], strict=True):
            image = read(path)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            record = {"delta": delta.tolist()}
            for condition in ("original", "shifted"):
                im = image if condition == "original" else translate(image, delta)
                gt = truth if condition == "original" else translate_mask(truth, delta)
                log = {"truth": int(gt.sum())}
                for name, offset in alternatives(
                    im, policy.ridge, policy.learned
                ).items():
                    values = offset.tolist()
                    if scan is not None:
                        mask, _ = scan.masks(
                            im, {"spatial": limits[condition][name]}, offset=offset
                        )["spatial"]
                        if mask.any():
                            values.extend([int((mask & gt).sum()), int(mask.sum())])
                    log[name] = values
                record[condition] = log
            result["images"][group + "/" + path.stem] = record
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
            separators=(",", ":"),
        )
    )
