"""Refit only the movement mask and audit its response to a translated scene."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .free_space import FreeSpace
from .landmark_support import CenterColor
from .mobile_parts import MobileInventory, movement_region
from .patch_search import PatchSearch


def shift(image, dx, dy):
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv.warpAffine(image, matrix, image.shape[1::-1])


def statistics(records):
    hits, predicted, foreground = map(sum, zip(*records, strict=True))
    values = [2 * h / (p + t) for h, p, t in records if t]
    return {
        "images": len(records),
        "hits": hits,
        "predicted": predicted,
        "foreground": foreground,
        "dice": 2 * hits / (predicted + foreground) if predicted + foreground else None,
        "mean": float(np.mean(values)) if values else None,
    }


def pose_masks(model, image):
    """Map predictions from rotated and exposure-adjusted views back to the input."""
    for turns in range(4):
        view = np.ascontiguousarray(np.rot90(image, turns))
        yield str(turns * 90), np.rot90(model.predict(view), -turns)
    for gain in (0.8, 1.2):
        view = np.uint8(np.clip(image.astype("f") * gain, 0, 255))
        yield f"{gain}x", model.predict(view)


def run(root, report, init=None, pose=False):
    if not report.get("free_space") or not report.get("patch_search"):
        raise ValueError("Supply a patch-search report with free-space enabled")
    seed = report["seed"]
    training = load_normals(root / "train/good")
    search = PatchSearch.learn(training)
    if search is None:
        raise ValueError("No recurring mobile parts found")
    points = np.stack([search.locate(im)[: search.count, :2] for im in training])
    radius = search.outer * max(training.shape[1:3]) / 192
    mobile = SimpleNamespace(
        radius=radius,
        region=movement_region(training, points, radius, seed),
        table=CenterColor.learn(training, points, radius, seed).table(),
    )
    if mobile.region is None:
        raise ValueError("No reliable movement region")
    model = FreeSpace.learn(training, mobile, seed if init is None else init)
    if model is None:
        raise ValueError("No occupancy targets")
    cases = sorted(
        key
        for key, record in report["per_image"].items()
        if record["events"] in (["missing"], ["missing_other"], ["type_shortage"])
    )
    if not cases:
        raise ValueError("No shortage alarms in this report")
    selected = "unbounded" if report["free_space"].get("direct") else "bounded"
    results = {}
    for j, key in enumerate(cases):
        path = root / "test" / (key + ".png")
        original = read(path)
        group = path.parent.name
        gt = (
            load_mask(root, group, path, original.shape[:2])
            if group != "good"
            else np.zeros(original.shape[:2], bool)
        )
        if pose:
            for name, mask in pose_masks(model, original):
                counts = [int((mask & gt).sum()), int(mask.sum()), int(gt.sum())]
                results.setdefault(name, []).append(counts)
            continue
        for offset in (0, 4, 12, 24):
            dx, dy = ((offset, 0), (0, offset), (-offset, 0), (0, -offset))[j % 4]
            im = shift(original, dx, dy)
            truth = shift(gt.astype("uint8"), dx, dy) > 0
            if truth.sum() != gt.sum():
                raise ValueError(f"Shift clips the annotation for {key}")
            inside, occupied = model.fields(im)
            masks = {
                "prior": MobileInventory.unoccupied(mobile, im),
                "fixed": mobile.region & (occupied <= np.log(2)),
                "bounded": model.predict(im, mobile),
                "unbounded": (inside > 0) & (occupied <= np.log(2)),
            }
            if not offset:
                masks["edge_labels"] = mobile.region & ~model.occupied_target(im)
            for method, mask in masks.items():
                counts = [int((mask & truth).sum()), int(mask.sum()), int(truth.sum())]
                if method == selected and offset == 0 and init in (None, seed):
                    expected = [
                        report["per_image"][key][k]
                        for k in ("hits", "predicted", "foreground")
                    ]
                    if counts != expected:
                        raise ValueError(
                            f"Refit disagrees with original mask counts for {key}"
                        )
                results.setdefault(offset, {}).setdefault(method, []).append(counts)
    if pose:
        return {k: statistics(v) for k, v in results.items()}
    return {
        offset: {k: statistics(v) for k, v in rows.items()}
        for offset, rows in results.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--init", type=int, help="Override only the free-space seed")
    parser.add_argument(
        "--pose",
        action="store_true",
        help="Test direct masks under rotation and exposure changes",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    report = json.loads(args.report.read_text())
    print(json.dumps(run(args.root, report, args.init, args.pose)))
