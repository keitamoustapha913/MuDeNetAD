"""Recount the patch-origin additions wherever validation accepts the partition."""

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
from .patch_origin import PatchOrigin, RegionInventory, combine
from .region_transfer import RegionTransfer
from .role_vacancy_check import GROUPS


def check(root, seed, *, rows=None, replay=False):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    origin = PatchOrigin.learn(train, val, seed)
    result = {
        "reliability": origin.reliable,
        "variable": origin.variable.tolist(),
        "images": {},
    }
    if not origin.active:
        return result
    if rows is None:
        detector = learn_landmarks(train, seed, refine=True)
        if detector is None:
            rows = {}
        else:

            def locate(im):
                return np.column_stack(detector.locate(im))

            rows = {
                "radius": getattr(detector, "radius", 3),
                "train": np.stack([locate(im) for im in train]),
                "val": np.stack([locate(im) for im in val]),
            }
    route, model = fit_scan(train, val, rows, seed) if rows else ("abstain", None)
    result["route"] = route
    inventory = (
        RegionInventory.learn(origin, train, val, rows, seed, model.scan.vacancy)
        if route == "spatial"
        else None
    )
    transfer = RegionTransfer.learn(origin, inventory, train, val, seed)
    if inventory:
        result["expected"] = inventory.net.expected.tolist()
        result["margin"] = float(inventory.net.limit)
    for group in GROUPS:
        for index, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            image = read(path)
            prior = np.zeros(image.shape[:2], bool)
            row = None
            if model is not None:
                row = rows[group][index] if group in rows else locate(image)
                prior = model.masks(image, row)[
                    "path" if route == "spatial" else "ranked"
                ]
            masks = {"prior": prior, **combine(origin, inventory, image, row, prior)}
            if transfer:
                masks.update(transfer.masks(image, masks["inventory"], row, inventory))
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros_like(prior)
            )
            item = {"truth": int(truth.sum()), "area": truth.size}
            for key, mask in masks.items():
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
    cv.setNumThreads(1)
    torch.set_num_threads(1)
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
