"""Recount logical localization including unchanged images from paired_code_check."""

import argparse
import json
from pathlib import Path

from .paired_code_results import summarize

METHODS = (
    "footprint",
    "raw",
    "supported",
    "shuffled",
    "reference",
    "neural",
    "neural_shuffled",
)


def compare(base, record):
    if base["links"] != record["links"] or base["evidence"] != record["evidence"]:
        raise ValueError("Different fitted links")
    changes = record["images"]
    if set(changes) != {k for k, v in base["images"].items() if v[-1]}:
        raise ValueError("Conflict set changed")
    results = {}
    for method in METHODS:
        rows = {}
        gain = area = better = worse = 0
        for key, (t, _, _, h, p, links) in base["images"].items():
            a, b = h, p
            if links:
                if changes[key]["footprint"] != [h, p]:
                    raise ValueError("Baseline mismatch")
                a, b = changes[key][method]
            rows[key] = [t, h, p, a, b, links]
            if key.startswith("logical_anomalies/"):
                gain += a - h
                area += b - p
                better += int(a * (p + t) > h * (b + t))
                worse += int(a * (p + t) < h * (b + t))
        metrics = summarize(rows, True)
        if metrics is not None:
            metrics.update(gain=gain, area=area, better=better, worse=worse)
        results[method] = metrics
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    base = json.loads(args.base.read_text())
    for name, runs in json.loads(args.archive.read_text()).items():
        for seed, record in runs.items():
            for method, stats in compare(base[name][seed], record).items():
                print(name, seed, method, stats)
