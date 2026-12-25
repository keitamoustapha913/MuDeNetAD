"""Measure reference alignment on identical upstream decisions and thresholds."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .stationary import Stationary, gray, register


def contrast_energy(g, ref):
    """Measure absent contrast with the same effective 26-pixel pooling width."""
    center = np.median(ref)
    delta = np.uint8(np.abs(ref.astype("f") - center))
    threshold, support = cv.threshold(delta, 0, 1, cv.THRESH_OTSU)
    missing = (support > 0) & (np.abs(g.astype("f") - center) <= threshold)
    return float(cv.blur(missing.astype("f"), (26, 26)).max())


def contrast_control(ref, validation, seed):
    """Compare clean and edited scores using the same validation erasures."""
    delta = np.uint8(np.abs(ref.astype("f") - np.median(ref)))
    _, support = cv.threshold(delta, 0, 1, cv.THRESH_OTSU)
    points = np.column_stack(np.where(support))
    rng = np.random.default_rng(seed)
    clean = []
    synthetic = []
    for im in validation:
        g = gray(im)
        aligned = register(g, ref)
        clean.append(contrast_energy(g, aligned))
        y, x = points[rng.integers(len(points))]
        edited = g.copy()
        cv.rectangle(
            edited, (x - 24, y - 24), (x + 24, y + 24), float(np.median(aligned)), -1
        )
        synthetic.append(contrast_energy(edited, aligned))
    return [max(clean), float(np.percentile(synthetic, 10))]


def compare(model, image):
    aligned = model.predict(image)
    score, mask = model.response(gray(image), model.ref)
    return {"aligned": aligned, "unaligned": mask if score > model.limit else None}


def probe(root, baseline):
    report = json.loads((baseline / "report.json").read_text())
    if report.get("inventory_method") != "support" or report.get("split") != "all":
        raise ValueError("Expected complete repeated-zone predictions")
    rows = report["per_image"]
    if any("missing_structure" in row["events"] for row in rows.values()):
        raise ValueError("Use a baseline with stationary detection disabled")
    validation = load_normals(root / "validation/good")
    model = Stationary.learn(
        load_normals(root / "train/good"),
        validation,
        report["seed"],
    )
    if model is None:
        raise ValueError("Normal and synthetic responses do not separate")
    result = {
        "limits": [model.normal, model.edited, model.limit],
        "contrast_control": contrast_control(model.ref, validation, report["seed"]),
        "aligned": {},
        "unaligned": {},
    }
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            key = f"{group}/{path.stem}"
            if rows[key]["events"]:
                continue
            candidates = compare(model, read(path))
            for name, mask in candidates.items():
                if mask is None:
                    continue
                hits = foreground = 0
                if group != "good":
                    truth = load_mask(root, group, path, mask.shape)
                    hits = int((mask & truth).sum())
                    foreground = int(truth.sum())
                result[name][key] = [hits, int(mask.sum()), foreground]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(json.dumps(probe(args.root, args.baseline), indent=2, allow_nan=False))
