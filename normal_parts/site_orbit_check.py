"""Refit localized inventory models and record their independent decisions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .five_product_audit import COUNTS
from .site_orbit import calibrate, classifier, discover, learn, predict


def run(root):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    masks = list(discover(train, val))
    if len(masks) != 1:
        return None
    model = learn(train, masks[0])
    if model is None:
        return None
    results = {}
    for s in (42, 7):
        clf = classifier(model[-1], s)
        rate = calibrate(model, clf, val)
        print(
            s, model[1:3], model[3].shape, clf[-2:] if clf else None, rate, flush=True
        )
        rows = {}
        for p in sorted(root.glob("test/*/*.png")):
            im = read(p)
            action, area = predict(model, clf, im)
            k = p.parent.name + "/" + p.stem
            rows[k] = None
            if area is not None:
                mask = cv.resize(area.astype("f"), im.shape[:2][::-1]) > 0.5
                hit = (
                    0
                    if p.parent.name == "good"
                    else int(
                        (mask & load_mask(root, p.parent.name, p, mask.shape)).sum()
                    )
                )
                rows[k] = [action, hit, int(mask.sum())]
        results[str(s)] = {
            "rate": rate,
            "rows": rows,
            "area": int(
                (cv.resize(model[0].astype("f"), im.shape[:2][::-1]) > 0.5).sum()
            ),
        }
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five collections")
    routes = archive("site_assort")
    data = {r.name: run(r) if routes[r.name] else None for r in roots}
    with lzma.open("normal_parts_site_orbit.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
