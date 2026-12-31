"""Fit on healthy photos and evaluate predicted pixels without saved experiments."""

import argparse
import json
from pathlib import Path
from statistics import median

import cv2 as cv
import torch

from .live_inventory_check import measure
from .live_scene import fit_scenes

TARGETS = {"logical_anomalies": 80, "structural_anomalies": 85, "combined": 80}


def score(records, group):
    goal = TARGETS[group]
    actual = predicted = hits = healthy = alarms = 0
    individual = []
    missed, located = [], []
    empty = 0
    for key, (n, h, a) in records.items():
        category = key.split("/")[0]
        if category not in ("good", "logical_anomalies", "structural_anomalies"):
            raise ValueError(f"Unknown category for {key}")
        if (category == "good") != (n == 0) or not 0 <= h <= min(n, a):
            raise ValueError(f"Invalid pixel counts for {key}")
        if category == "good":
            healthy += 1
            alarms += int(a > 0)
        elif group == "combined" or group == category:
            individual.append(200 * h / (n + a))
            (located if h else missed).append(n)
            empty += int(a == 0)
        else:
            continue
        actual += n
        predicted += a
        hits += h
    if not individual or not healthy:
        raise ValueError(f"Missing healthy or defective photographs for {group}")
    return {
        "target": goal,
        "passed": 200 * hits > goal * (actual + predicted),
        "pooled": 200 * hits / (actual + predicted),
        "mean": sum(individual) / len(individual),
        "count": len(individual),
        "overlap": len(located),
        "empty_predictions": empty,
        "misplaced_predictions": len(missed) - empty,
        "median_missed_area": median(missed) if missed else None,
        "median_located_area": median(located) if located else None,
        "missed_area_percent": 100 * sum(missed) / actual,
        "healthy": healthy,
        "healthy_alarms": alarms,
        "precision": 100 * hits / predicted if predicted else 0.0,
        "recall": 100 * hits / actual,
        "iou": 100 * hits / (actual + predicted - hits),
        "actual_pixels": actual,
        "predicted_pixels": predicted,
        "correct_pixels": hits,
    }


def report(collections):
    if not collections:
        raise ValueError("No photographs")

    def summarize(records):
        return {group: score(records, group) for group in TARGETS}

    products = {name: summarize(rows) for name, rows in collections.items()}
    combined = {
        (key + "/" + name): row
        for name, rows in collections.items()
        for key, row in rows.items()
    }
    return {
        "products": products,
        "all": summarize(combined),
        "passed": sum(m["passed"] for p in products.values() for m in p.values()),
        "targets": len(products) * len(TARGETS),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Resume complete product measurements from this directory",
    )
    args = parser.parse_args()
    if len({root.name for root in args.roots}) != len(args.roots):
        parser.error("Use distinct collection names")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if args.checkpoint is not None:
        from .live_resume import resume

        rows = resume(args.roots, args.seed, args.checkpoint)
    else:
        models = fit_scenes(args.roots, args.seed)
        rows = {
            root.name: measure(root, model)
            for root, model in zip(args.roots, models, strict=True)
        }
    print(json.dumps({"seed": args.seed, **report(rows)}, allow_nan=False))
