"""Audit recurring landmarks against independently fitted normal-image proxies."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .area_landmarks import AreaNet, learn_landmarks
from .data import load_normals, register
from .landmark_check import compare, references


def proxies(method, train, validation):
    """Only the evaluation uses a choice of reference measurement."""
    if method == "motion":
        from .atlas import Atlas, detail
        from .discovery import appearance_modes, discover, regions, track

        aligned, _, _ = register(train)
        labels = appearance_modes(aligned, 42)
        flow = track(aligned, labels)
        masks, _ = discover(flow, 42)
        features = np.stack([detail(im) for im in aligned])
        atlases = [Atlas(features, labels, box) for box in regions(masks, flow)]
        stable = [
            a for a in atlases if np.all(a.displacement < np.array(a.box[2:]) * 0.5)
        ]
        return [np.array([a.match(detail(im))[1] for a in stable]) for im in validation]
    if method == "interior":
        from .materials import compartments
        from .nested import NestedInventory, centers

        level, parts = compartments(train)
        for part in parts:
            group = NestedInventory.discover(train, part, level, 42)
            if group is not None:
                return [
                    centers(im, part, level)[: group[0].count, :2] for im in validation
                ]
        raise ValueError("No recurring group inside a compartment")
    return references(train, validation)[1]


def tracking(points, targets):
    """Compare vertical displacement with a stationary, leave-one-out prediction."""
    ordered = []
    for p, t in zip(points, targets, strict=True):
        if len(p) != len(t):
            return None
        _, j = linear_sum_assignment(cdist(t, p))
        ordered.append(p[j])
    estimate = np.stack(ordered)[:, :, 1]
    observed = np.stack(targets)[:, :, 1].astype(float)

    def residual(a):
        return (a - a.mean(0)) * len(a) / (len(a) - 1)

    return {
        "fixed_y_mae": np.abs(residual(observed)).mean(0).tolist(),
        "offset_corrected_y_mae": np.abs(residual(observed - estimate))
        .mean(0)
        .tolist(),
    }


def chroma_centers(image, points):
    """Diagnostic only. Measure the centroid of saturation around each response."""
    h, w = image.shape[:2]
    radius = round(0.1 * max(h, w))
    saturation = cv.cvtColor(image, cv.COLOR_BGR2HSV)[:, :, 1]
    result = points.copy()
    for i, (x, y) in enumerate(points):
        x, y = round(x), round(y)
        yy, xx = np.mgrid[
            max(0, y - radius) : min(h, y + radius),
            max(0, x - radius) : min(w, x + radius),
        ]
        weights = saturation[yy, xx] * ((xx - x) ** 2 + (yy - y) ** 2 < radius**2)
        if weights.any():
            result[i] = [np.average(coord, weights=weights) for coord in (xx, yy)]
    return result


def center_diagnostics(points, validation, targets, motion):
    refined = [chroma_centers(im, p) for im, p in zip(validation, points, strict=True)]
    hits = 0
    for im, t, p in zip(validation, targets, refined, strict=True):
        distances = cdist(t, p)
        i, j = linear_sum_assignment(distances)
        hits += int((distances[i, j] < 3 * max(im.shape[:2]) / 96).sum())
    record = {"chroma_matches": hits}
    if motion:
        record["tracking"] = tracking(points, targets)
        record["chroma_tracking"] = tracking(refined, targets)
    return record


def check(root, method, *, refine=False):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    result = {}
    targets = None
    for seed in (42, 7):
        model = learn_landmarks(train, seed, refine=refine)
        if model is None:
            result[str(seed)] = None
            continue
        if targets is None:
            targets = proxies(method, train, validation)
        record = {"model": type(model).__name__, "count": model.count}
        if refine:
            record["refined"] = getattr(model, "refined", False)
        for name, linear in (("projection", True), ("network", False)):
            record[name] = {
                str(g): compare(model, validation, targets, g, linear)
                for g in (1, 0.8, 1.2)
            }
        if isinstance(model, AreaNet):
            points = [model.locate(im)[0][: model.count] for im in validation]
            record.update(
                center_diagnostics(points, validation, targets, method == "motion")
            )
        result[str(seed)] = record
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--reference", choices=("motion", "interior", "automatic"), default="automatic"
    )
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(
        json.dumps(
            {r.name: check(r, args.reference, refine=args.refine) for r in args.roots},
            indent=2,
            allow_nan=False,
        )
    )
