"""Summarize normal score drift and the spatial concentration of false alarms."""

import json
import sys
from pathlib import Path

import numpy as np


def describe(rows):
    if not rows:
        raise ValueError("Empty split")
    peaks = np.asarray([r[:3] for r in rows])
    features = np.asarray([r[3] for r in rows])
    if features.shape != (len(rows), 3, 6) or not np.isfinite(features).all():
        raise ValueError("Malformed patch")
    return {
        "count": len(rows),
        "column_bins_40px": np.bincount(
            peaks[:, 2].astype(int) // 40, minlength=16
        ).tolist(),
        "scores": np.percentile(peaks[:, 0], [0, 50, 95, 100]).tolist(),
        "positions": np.percentile(peaks[:, 1:], [10, 50, 90], axis=0).tolist(),
        "median": np.median(features, axis=0).tolist(),
    }


def summarize(runs, ref):
    output = {}
    for seed, splits in runs.items():
        limit = max(r[0] for r in splits["validation"])
        key = f"both_{seed}"
        alarms = [r for r in splits["test"] if r[0] > limit]
        if limit != ref[0][key] or len(alarms) != ref[1][key]:
            raise ValueError("Failed to reproduce validation or test peaks")
        train_limit = max(r[0] for r in splits["train"])
        output[seed] = {
            "splits": {name: describe(rows) for name, rows in splits.items()},
            "alarms": describe(alarms) if alarms else None,
            "training_exceeds_validation": sum(r[0] > limit for r in splits["train"]),
            "above_both": sum(r[0] > train_limit for r in alarms),
        }
    return output


if __name__ == "__main__":
    refs = {
        p: data
        for p, *data in map(
            json.loads, Path("texture_relation_results.txt").read_text().splitlines()
        )
    }
    for p, runs in map(json.loads, Path(sys.argv[1]).read_text().splitlines()):
        print(json.dumps([p, summarize(runs, refs[p])], allow_nan=False))
