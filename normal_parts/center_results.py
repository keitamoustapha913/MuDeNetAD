"""Recount missing-component masks including clean false positives."""

import argparse
import json
from pathlib import Path

from .crop_evidence_check import GROUPS, summarize
from .read_report import read_report


def report(records, condition, fallback):
    good, logical, structural = [
        summarize(records, condition, k, fallback) for k in GROUPS
    ]
    if not logical["images"]:
        return None
    denominator = (
        logical["predicted"] + logical["foreground"] + good.get("predicted", 0)
    )
    return {
        "logical_candidates": logical["images"],
        "logical_masks": logical["alarms"],
        "clean_alarms": good.get("alarms", 0),
        "structural_alarms": structural.get("alarms", 0),
        "dice": 2 * logical["hits"] / denominator if denominator else None,
        "mean": logical["mean"],
    }


def summary(runs, condition="shifted"):
    seeds = sorted({seed for records in runs.values() for seed in records})
    result = {}
    for seed in seeds:
        records = [item[seed] for item in runs.values()]
        result[seed] = {
            name or "baseline": report(records, condition, name)
            for name in (
                None,
                "covered",
                "visible",
                "zero",
                "neutral",
                "pooled",
                "spatial",
            )
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--section", choices=["runs", "501", "502"], default="runs")
    parser.add_argument(
        "--condition", choices=["original", "shifted"], default="shifted"
    )
    args = parser.parse_args()
    archive = read_report(args.archive)
    records = archive[args.section] if "runs" in archive else archive
    print(
        json.dumps(
            summary(records, args.condition),
            indent=2,
            allow_nan=False,
        )
    )
