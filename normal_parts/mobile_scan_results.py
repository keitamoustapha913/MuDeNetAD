"""Recount all logical defects and report where mobile shortages were called."""

import argparse
import json
from pathlib import Path

from .linked_scan_results import metrics


def summary(record):
    rows = record["images"]
    if not rows:
        if record["route"] == "abstain":
            return {"abstain": None}
        raise ValueError("No predictions available")
    methods = (
        (
            "landmark",
            "single",
            "rotated",
            "percentile",
            "mobile",
            "count",
            "unverified",
            "inventory",
            "extended",
            "raw_axis",
            "individual",
            "length",
            "supported",
            "first_angle",
            "allow_overlap",
            "ranked",
        )
        if record["route"] == "mobile"
        else ("path",)
    )
    result = {}
    for method in methods:
        alarms = {k: v for k, v in rows.items() if v[method][1]}
        counts = metrics({k: {**v, "prior": [0, 0]} for k, v in rows.items()}, method)
        if method in (
            "extended",
            "raw_axis",
            "individual",
            "length",
            "supported",
            "first_angle",
            "allow_overlap",
            "ranked",
        ):
            small = {
                k: {**v, "prior": [0, 0]}
                for k, v in rows.items()
                if v["truth"] < 100000
            }
            counts["small"] = metrics(small, method)
        counts["hits"] = sum(
            v[method][0]
            for k, v in alarms.items()
            if k.startswith("logical_anomalies/")
        )
        counts["structural_pixels"] = sum(
            v[method][1]
            for k, v in alarms.items()
            if k.startswith("structural_anomalies/")
        )
        result[method] = counts
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    for product, runs in json.loads(args.archive.read_text()).items():
        for seed, record in runs.items():
            for method, counts in summary(record).items():
                print(product, seed, method, counts)
