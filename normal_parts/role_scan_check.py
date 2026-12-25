"""Evaluate vacancy predictions on every test image, including count-preserving defects."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .role_camera_check import translate
from .role_scan import RoleScan
from .role_vacancy_check import GROUPS, detect, translate_mask
from .vacancy import Vacancy


def check(root, seed, rows=None, *, mass=False):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    if rows is None:
        rows = detect(train, root, seed)
    vacancy = Vacancy.learn(
        train, validation, rows["train"], rows["val"], float(rows["radius"]), seed
    )
    if vacancy is None:
        return {"usable": False}
    model = RoleScan.fit(vacancy, train, rows["train"], seed)
    if mass:
        from .role_mass import RoleMass

        surplus = RoleMass.fit(model, train, rows["train"], float(rows["radius"]), seed)
    out = {"usable": True, "roles": len(model.centers)}
    for condition in ("original", "shifted"):
        shifted = condition == "shifted"
        held = [
            translate(im, d) if shifted else im
            for im, d in zip(validation, rows["val_delta"], strict=True)
        ]
        limits = model.calibrate(held)
        record = {"limits": limits, "images": {}}
        if mass:
            record["mass"] = surplus.calibrate(held)
        for group in GROUPS:
            paths = sorted((root / "test" / group).glob("*.png"))
            for path, delta in zip(paths, rows[group + "_delta"], strict=True):
                image = read(path)
                truth = (
                    load_mask(root, group, path, image.shape[:2])
                    if group != "good"
                    else np.zeros(image.shape[:2], bool)
                )
                if shifted:
                    image = translate(image, delta)
                    truth = translate_mask(truth, delta)
                item = {"foreground": int(truth.sum())}
                predictions = model.masks(image, limits)
                if mass:
                    missing, absent = predictions["spatial"]
                    for key, (extra, roles) in surplus.masks(
                        image, record["mass"]
                    ).items():
                        predictions[key] = (extra, roles)
                        predictions[key + "_union"] = (
                            extra | missing,
                            sorted(set(absent + roles)),
                        )
                        if key == "learned" and (absent or roles):
                            for name, mask in surplus.footprints(
                                image, absent, extra
                            ).items():
                                predictions[name] = (mask, sorted(set(absent + roles)))
                for key, (mask, roles) in predictions.items():
                    if roles:
                        item[key] = [int((mask & truth).sum()), int(mask.sum()), roles]
                record["images"][group + "/" + path.stem] = item
        out[condition] = record
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--mass", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                r.name: {str(s): check(r, s, mass=args.mass) for s in (42, 7)}
                for r in args.roots
            },
            allow_nan=False,
        )
    )
