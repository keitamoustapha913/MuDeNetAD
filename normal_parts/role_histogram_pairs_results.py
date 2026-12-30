"""Recount pair conflicts only where the vacancy branch abstained."""

import argparse
import json
import math
from pathlib import Path

from .multi_vacancy_results import annotations, combine, metrics, singles
from .role_histogram_pairs import METHODS


def extend(base, record):
    gains = record["gain"]
    if (
        not gains
        or len(gains) != len(record["shuffled"])
        or any(not math.isfinite(x) or x > 1 for x in gains + record["shuffled"])
    ):
        raise ValueError("Invalid validation gains")
    images = record["images"]
    if not images.keys() <= base.keys() or (images and max(gains) <= 0.5):
        raise ValueError("Unexpected pair candidates")
    results = {}
    for key, (t, options) in base.items():
        previous = options[-1]
        actual, extra = images.get(key, (t, [[0, 0]] * len(METHODS)))
        if (
            t != actual
            or len(extra) != len(METHODS)
            or any(not 0 <= h <= min(p, t) for h, p in extra)
        ):
            raise ValueError("Incorrect pair counts")
        h, p = extra[1]
        u, v = extra[2]
        if bool(p) != bool(v) or u < h or v - u < p - h:
            raise ValueError("Inconsistent envelope counts")
        results[key] = (
            t,
            [previous] + ([previous] * len(METHODS) if previous[1] else extra),
        )
    return results


def report(truth, seed, records):
    prior = singles(seed)
    multiple = json.loads(Path("normal_parts_multi_vacancy_results.json").read_text())[
        str(seed)
    ]
    if not truth.keys() == prior.keys() == multiple.keys() == records.keys():
        raise ValueError("Product set changed")
    combined = {}
    for product, actual in truth.items():
        base = combine(actual, prior[product], multiple[product] or {})
        rows = extend(base, records[product])
        combined.update({key + "@" + product: row for key, row in rows.items()})
    return {
        group: {
            name: metrics(combined, group, i)
            for i, name in enumerate(("vacancy", *METHODS))
        }
        for group in ("logical_anomalies", "structural_anomalies", "combined")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(
        Path("normal_parts_role_histogram_pairs_results.json").read_text()
    )
    for seed, rows in archive.items():
        print(seed, json.dumps(report(truth, seed, rows), indent=2))
