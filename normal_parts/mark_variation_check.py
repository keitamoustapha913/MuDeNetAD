"""Measure the gap between synthetic and real marks using unchanged proposals."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mark_contrast import proposals
from .mark_search import edits, rankfit, samples
from .mark_variation import variations
from .material_marks import discover, ratings
from .material_marks_check import arc_edits


def cases(root, area):
    valid = load_normals(root / "validation/good")
    good = load_normals(root / "test/good")
    for group, images in [("validation", valid), ("healthy", good)]:
        for i, image in enumerate(images):
            yield group, i, image, None
    for i, (paint, shade, mask) in enumerate(
        edits(good, arc_edits(area, good, seed=3291))
    ):
        yield "paint", i, paint, mask
        yield "shade", i, shade, mask
    for i, (paint, shade, mask) in enumerate(variations(area, good, seed=3291)):
        yield "mixed_paint", i, paint, mask
        yield "mixed_shade", i, shade, mask
    group = "structural_anomalies"
    for path in sorted((root / "test" / group).glob("*.png")):
        image = read(path)
        yield "real", path.stem, image, load_mask(root, group, path, image.shape[:2])


def views(region, cases):
    for group, name, image, mask in cases:
        hits = proposals(image, region)
        labels = np.array(
            [mask is not None and bool(mask[y, x]) for (x, y, _), _ in hits], bool
        )
        yield group, name, labels, [patch for _, patch in hits]


def record(scores, labels):
    if not len(scores):
        return None, False, None
    best = int(np.argmax(scores))
    correct = float(max(scores[labels])) if labels.any() else None
    return float(scores[best]), bool(labels[best]), correct


def summarize(rows):
    peaks = [s for s, _, _ in rows["validation"].values() if s is not None]
    if not peaks:
        raise ValueError("No validation proposals")
    limit = max(peaks)
    result = {"threshold": limit}
    for group, items in rows.items():
        present = [v for v in items.values() if v[0] is not None]
        inside = [v for _, _, v in present if v is not None]
        alarms = [ok for score, ok, _ in present if score > limit]
        result[group] = {
            "images": len(items),
            "median_peak": float(np.median([s for s, _, _ in present]))
            if present
            else None,
            "eligible": len(inside),
            "median_inside": float(np.median(inside)) if inside else None,
            "first": sum(ok for _, ok, _ in present),
            "alarms": len(alarms),
            "correct_alarms": sum(alarms),
        }
    result["details"] = rows["real"]
    return result


def evaluate(model, bank):
    rows = {}
    for group, name, labels, patches in bank:
        scores = ratings(model, patches) if patches else []
        rows.setdefault(group, {})[name] = record(scores, labels)
    return summarize(rows)


def audit(root):
    train = load_normals(root / "train/good")
    region = discover(train)
    if region is None:
        return None
    bank = list(views(region, cases(root, region[0])))
    result = {}
    for method, pairs in [
        ("fixed", edits(train, arc_edits(region[0], train))),
        ("variable", variations(region[0], train)),
    ]:
        data = list(samples(region, pairs, proposals))
        result[method] = {}
        for seed in (42, 7):
            model = rankfit(*zip(*data), seed) if data else None
            result[method][seed] = evaluate(model, bank) if model is not None else None
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in args.roots:
        print(json.dumps([root.name, audit(root)], allow_nan=False), flush=True)
