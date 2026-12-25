"""Measure whether long smooth edges explain residual mobile surface errors.

This diagnostic leaves saved predictions unchanged. It uses the learned
movement envelope and calibrates the maximum response on normal images.
"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import BIN, load_mask

from .data import read
from .mobile_profile import profile, ridge


def response(image, box, detector):
    x, y, w, h = box
    margin = round(min(w, h) / 18)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    roi = gray[y + margin : y + h - margin, x + margin : x + w - margin]
    lines = detector.detect(roi)[0]
    if lines is None:
        return 0, None
    lines = lines.reshape(-1, 2, 2) + [x + margin, y + margin]
    lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    for i in np.argsort(-lengths):
        if lengths[i] < 4 * margin:
            break
        radius = round(1.6 * margin)
        values, normal = profile(gray, lines[i], radius)
        band = values[:, radius - margin // 2 : radius]
        median = np.median(band, 0)
        if median.max() <= 130:
            continue
        change = np.median(np.abs(np.diff(band, axis=0)).mean(1))
        score = lengths[i] / (1 + float(change) / 10)
        mask = ridge(gray.shape, lines[i], values, normal, margin)
        return float(score), mask > 0
    return 0, None


def probe(root, output):
    run = json.loads((output / "report.json").read_text())
    if run.get("inventory_method") != "mobile" or run["split"] != "all":
        raise ValueError("Expected a complete mobile inventory evaluation")
    box = run["regions"][0]
    detector = cv.createLineSegmentDetector()

    def measure(path):
        return response(read(path), box, detector)

    return audit_proposals(root, output, run, measure)


def audit_proposals(root, output, run, measure):
    limits = {
        group: max(
            measure(path)[0] for path in sorted((root / group / "good").glob("*.png"))
        )
        for group in ("train", "validation")
    }
    changed = {}
    for key, row in run["per_image"].items():
        name = key + ".png"
        score, mask = measure(root / "test" / name)
        if score <= max(limits.values()):
            continue
        old = cv.imread(str(output / "maps" / name), cv.IMREAD_GRAYSCALE) >= BIN
        if np.any(old & mask):
            mask |= old
        group = key.split("/")[0]
        truth = (
            load_mask(root, group, Path(name), mask.shape)
            if group != "good"
            else np.zeros_like(mask)
        )
        changed[key] = {
            "score": score,
            "before": row["dice"],
            "after": float(2 * (mask & truth).sum() / (mask.sum() + truth.sum())),
            "predicted": int(mask.sum()),
            "hits": int((mask & truth).sum()),
        }
    return {"limits": limits, "proposals": changed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps(probe(args.root, args.output), indent=2))
