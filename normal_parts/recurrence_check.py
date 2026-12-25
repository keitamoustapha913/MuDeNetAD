"""Measure proposal recovery on normal views under controlled observation errors."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .data import load_normals, read
from .palette import PaletteNet, choose, proposals, recurring_centers
from .recurrence import RecurrenceNet


def recovered(reference, result):
    if result is None or len(result) != len(reference):
        return False
    between = cdist(reference, reference)
    np.fill_diagonal(between, np.inf)
    distances = cdist(reference, result)
    i, j = linear_sum_assignment(distances)
    return bool(np.all(distances[i, j] < 0.25 * between.min(1)))


def corrupt(rows, size, mode, rng):
    if mode == "scatter":
        return [rng.random(row.shape) * size for row in rows]
    altered = [row.copy() for row in rows]
    for i in rng.choice(len(rows), int(np.ceil(len(rows) / 5)), replace=False):
        points = altered[i]
        if mode in ("drop", "replace") and len(points):
            points = np.delete(points, rng.integers(len(points)), axis=0)
        if mode in ("extra", "replace"):
            points = np.vstack([points, rng.random(2) * size])
        altered[i] = points
    return altered


def compare(rows, size, model, repeats, trial_seed):
    # The unperturbed baseline is a reference for consistency, not a label.
    reference = recurring_centers(rows)
    rng = np.random.default_rng(trial_seed)
    counts = {}
    for mode in ("drop", "extra", "replace", "scatter"):
        tally = np.zeros(2, dtype=int)
        for _ in range(repeats):
            altered = corrupt(rows, size, mode, rng)
            old = recurring_centers(altered)
            candidate = model.evaluate(altered)
            new = candidate[0] if candidate is not None and candidate[1] > 0.5 else None
            for i, centers in enumerate([old, new]):
                tally[i] += int(
                    centers is None
                    if mode == "scatter"
                    else recovered(reference, centers)
                )
        counts[mode] = {"exact_count": int(tally[0]), "learned": int(tally[1])}
    return counts


def description(candidate):
    if candidate is None:
        return None
    label, window, centers, _ = candidate
    return {"label": label, "window": window, "count": len(centers)}


def occlusion(validation, palette, model, reference):
    """Rerun all competing proposals on clean and partly obscured images."""
    report = {}
    for mode in ("clean", "occluded"):
        images = validation.copy()
        if mode == "occluded":
            rng = np.random.default_rng(2027)
            for i in rng.choice(
                len(images), int(np.ceil(len(images) / 5)), replace=False
            ):
                centers = reference[2]
                x, y = centers[rng.integers(len(centers))]
                radius = round(0.18 * min(images[i].shape[:2]))
                cv.circle(images[i], (round(x), round(y)), radius, (0, 0, 0), -1)
        candidates = list(proposals(palette.encode(images)))
        report[mode] = {}
        for name, net in (("exact_count", None), ("learned", model)):
            result = choose(candidates, net)
            report[mode][name] = bool(
                result is not None
                and result[0] == reference[0]
                and recovered(reference[2], result[2])
            )
    return report


def check(root, seed, repeats, trial_seed):
    paths = sorted((root / "train/good").glob("*.png"))
    images = np.stack([read(p) for p in paths[:: max(1, round(len(paths) / 45))]])
    net = PaletteNet.learn(images, seed)
    candidates = list(proposals(net.encode(images)))
    model = RecurrenceNet.learn(seed)
    old = choose(candidates, None)
    new = choose(candidates, model)
    report = {
        "views": len(images),
        "exact_count": description(old),
        "learned": description(new),
    }
    if old is not None:
        report["recovery"] = compare(
            old[3], images.shape[2:0:-1], model, repeats, trial_seed
        )
        report["validation"] = occlusion(
            load_normals(root / "validation/good"), net, model, old
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--trial-seed", type=int, default=2031)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    reports = {
        root.name: check(root, args.seed, args.trials, args.trial_seed)
        for root in args.roots
    }
    print(
        json.dumps(
            {
                "seed": args.seed,
                "trial_seed": args.trial_seed,
                "trials": args.trials,
                "products": reports,
            },
            indent=2,
        )
    )
