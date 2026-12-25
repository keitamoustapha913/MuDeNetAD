"""Recompute attachment masks with contrast disabled or endpoint direction reversed."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .attachment_end import AttachmentEnd
from .data import load_normals, read
from .landmark_inventory import LandmarkInventory
from .mobile_parts import MobileInventory
from .mobile_texture import example, train_texture


def fit(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    landmarks = learn_landmarks(train, seed, refine=True)
    if landmarks is None or landmarks.count != 2:
        raise ValueError("This control requires two mobile landmarks")
    inventory = LandmarkInventory.learn(landmarks, validation)
    if inventory is None or inventory.fixed:
        raise ValueError("No reliable mobile inventory")
    mobile = MobileInventory.learn(inventory, train, validation, seed, checked=True)
    if mobile is None:
        raise ValueError("No mobile texture model")
    data = np.stack(
        [
            example(
                im,
                landmarks.locate(im)[0][:2],
                mobile.locate(im)[:-1],
                inventory.radius,
            )
            for im in train
        ]
    )
    net = train_texture(data, seed)
    end = AttachmentEnd.learn(inventory, net, validation)
    if end is None:
        raise ValueError("No reliable attachment relationship")
    return inventory, net, end


def controls(image, points, radius, net, end):
    raw = replace(end, contrast=float("inf")).predict(image, net, points, radius)
    if raw is None:
        return {}
    masks = {"without_contrast": raw}
    forward = end.predict(image, net, points, radius)
    if forward is not None:
        reverse = replace(end, direction=-end.direction).predict(
            image, net, points, radius
        )
        masks.update(learned=forward, reversed=reverse, both=forward | reverse)
    return masks


def check(root, prior):
    report = json.loads((prior / "report.json").read_text())
    if (
        report.get("inventory_method") != "mobile"
        or "attachment_end" in report
        or report.get("split") != "all"
    ):
        raise ValueError("Supply the full mobile run with --no-attachment-end")
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    inventory, net, end = fit(root, report["seed"])
    out = {"seed": report["seed"], "calibration": vars(end), "splits": {}}
    for split in [
        "train/good",
        "validation/good",
        "test/good",
        "test/logical_anomalies",
        "test/structural_anomalies",
    ]:
        group = split.split("/")[-1]
        rows = {}
        for path in sorted((root / split).glob("*.png")):
            if (
                split.startswith("test/")
                and report["per_image"][f"{group}/{path.stem}"]["events"]
            ):
                continue
            image = read(path)
            points, scores = inventory.model.locate(image)
            if not scores[0] >= inventory.threshold > scores[1]:
                continue
            masks = controls(image, points, inventory.radius, net, end)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            rows[path.stem] = {
                key: {
                    "hits": int((value & truth).sum()),
                    "predicted": int(value.sum()),
                    "foreground": int(truth.sum()),
                }
                for key, value in masks.items()
            }
        out["splits"][split] = rows
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.prior), indent=2, allow_nan=False))
