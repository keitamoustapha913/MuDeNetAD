"""Diagnose search coverage, peak placement and cutoff losses on real damage."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import edge_search as search
from . import shared_edges as shared


def counts(score, truth, region, threshold):
    """Count annotation overlap, an exact peak hit, and a hit after calibration."""
    eligible = bool((truth & region).any())
    y, x = np.unravel_index(score.argmax(), score.shape)
    value = float(score[y, x])
    hit = value > 0 and bool(region[3 * y, 3 * x] and truth[3 * y, 3 * x])
    return np.array([1, eligible, hit, hit and value > threshold], dtype=int)


def diagnose(root, regions, data):
    limits = search.calibration(data, regions)
    totals = {
        s: {m: np.zeros((len(shared.WINDOWS), 4), int) for m in regions}
        for s in ("42", "7")
    }
    for key, outputs in data.items():
        group, stem = key.split("/")
        if group != "structural_anomalies":
            continue
        truth = load_mask(
            root,
            group,
            root / "test" / group / (stem + ".png"),
            next(iter(regions.values())).shape,
        )
        for seed, raw in outputs.items():
            for mode, mask in regions.items():
                thresholds = limits[mode][seed].max(0)[0]
                for i, score in enumerate(search.maps(raw, mask)):
                    totals[seed][mode][i] += counts(score, truth, mask, thresholds[i])
    return {s: {m: a.tolist() for m, a in group.items()} for s, group in totals.items()}


def report(root, masks, data):
    return {
        "raw": diagnose(root, masks, data),
        "adjusted": diagnose(root, masks, search.adjusted(data)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    discovered, models = shared.fit(roots)
    results = {}
    for root in roots:
        masks = search.regions(root, discovered[root])
        data = search.observations(root, models)
        results[root.name] = report(root, masks, data)
        del data
    print(json.dumps(results, separators=(",", ":"), allow_nan=False))
