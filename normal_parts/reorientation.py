"""Refit after a quarter turn to test dependence on absolute component coordinates."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .detector import Detector


def overlap(a, b):
    x, y, w, h = a
    u, v, r, s = b
    area = max(0, min(x + w, u + r) - max(x, u)) * max(0, min(y + h, v + s) - max(y, v))
    return area / (w * h + r * s - area)


def check(images, reference, seed):
    # The reference boxes are only used to assess the independently fitted model.
    rotated = np.ascontiguousarray(np.rot90(images, k=-1, axes=(1, 2)))
    detector = Detector.fit(rotated, seed)
    recovered = [
        (y, images.shape[1] - x - w, h, w)
        for x, y, w, h in [a.box for a in detector.atlases]
    ]
    return {
        "regions_back_in_original_frame": recovered,
        "best_iou": [
            max((overlap(b, r) for r in recovered), default=0) for b in reference
        ],
    }


def check_maps(root, report):
    """Refit in the rotated frame and compare only after restoring each map."""
    from .composition import fit

    reference = json.loads(report.read_text())
    if reference.get("split", "all") != "all":
        raise ValueError("A full reference run is required")

    def rotated(split):
        return np.ascontiguousarray(
            np.rot90(load_normals(root / split), k=-1, axes=(1, 2))
        )

    model = fit(
        rotated("train/good"),
        reference["seed"],
        straight_strip=reference.get("straight_strip", False),
    )
    model.calibrate(rotated("validation/good"))
    total = exact = changed = 0
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        images = sorted((root / "test" / group).glob("*.png"))
        maps = sorted((report.parent / "maps" / group).glob("*.png"))
        if not images or [p.name for p in images] != [p.name for p in maps]:
            raise ValueError(f"Incomplete or stale maps for {group}")
        for path, baseline in zip(images, maps):
            image = cv.rotate(read(path), cv.ROTATE_90_CLOCKWISE)
            score, _ = model.predict(image, relations=reference["relations"])
            restored = cv.rotate(
                np.uint8(np.rint(score * 255)), cv.ROTATE_90_COUNTERCLOCKWISE
            )
            before = cv.imread(str(baseline), cv.IMREAD_UNCHANGED)
            if before is None or before.shape != restored.shape:
                raise ValueError(baseline)
            difference = np.count_nonzero(restored != before)
            total += 1
            exact += int(difference == 0)
            changed += difference
    return {
        "model": type(model).__name__,
        "images": total,
        "identical_maps": exact,
        "changed_pixels": changed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--composition", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    if args.composition:
        print(json.dumps(check_maps(args.root, args.report)))
        raise SystemExit(0)
    normals = load_normals(args.root / "train/good")
    reference = json.loads(args.report.read_text())
    print(json.dumps(check(normals, reference["regions"], reference["seed"])))
