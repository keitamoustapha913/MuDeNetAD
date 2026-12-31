"""Recount the area-only replacement rule against the fresh reference run."""

import json
from pathlib import Path

from normal_parts.live_evaluate import report


def replay(reference, proposals):
    if not proposals.keys() <= reference.keys():
        raise ValueError("Unknown photograph")
    revised = reference.copy()
    changed = {}
    for key, counts in proposals.items():
        n, h, p = counts
        prior = reference[key]
        if n != prior[0] or not 0 <= h <= min(n, p):
            raise ValueError("Inconsistent annotation or overlap")
        if 0 < prior[2] < p:
            changed[key] = [prior, counts]
            revised[key] = counts
    return revised, changed


def compare(baseline, experiment, name):
    with baseline.open() as f:
        summary = json.loads(next(f))
        data = {}
        for line in f:
            product, key, *counts = line.split()
            rows = data.setdefault(product, {})
            if key in rows:
                raise ValueError("Duplicate photograph")
            rows[key] = list(map(int, counts))
    if report(data)["products"] != summary["products"]:
        raise ValueError("Baseline mismatch")
    accepted = []
    for line in experiment.read_text().splitlines():
        seed, pair, limit, total, proposals = json.loads(line)
        if total != len(data[name]):
            raise ValueError("Incomplete evaluation")
        updated, changed = replay(data[name], proposals)
        accepted.append({k: updated[k] for k in changed})
        scores = report({**data, name: updated})
        yield {
            "seed": seed,
            "pair": pair,
            "limit": limit,
            "changed": changed,
            "structural": scores["products"][name]["structural_anomalies"],
            "passed": scores["passed"],
        }

    if len(accepted) != 2:
        raise ValueError("Expected two proposal runs")
    proposals = {k: v for k, v in accepted[0].items() if k in accepted[1]}
    updated, changed = replay(data[name], proposals)
    scores = report({**data, name: updated})
    yield {
        "mode": "both",
        "changed": changed,
        "structural": scores["products"][name]["structural_anomalies"],
        "passed": scores["passed"],
    }


if __name__ == "__main__":
    for record in compare(
        Path("five_fresh_42.txt"),
        Path("surface_peak_review_results.txt"),
        "breakfast_box",
    ):
        print(json.dumps(record, allow_nan=False))
