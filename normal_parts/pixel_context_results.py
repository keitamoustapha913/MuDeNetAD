"""Replay paired normal pixel predictors against the five-product reference."""

import argparse
import json
import math
from pathlib import Path

from normal_parts.read_report import read_report

from .extent_audit import baseline
from .fragment_extent import LIMIT, enable_growth
from .fragment_extent_results import MODES, apply
from .logical_scan_results import summarize
from .verified_pair_results import validate

RULES = ("neural", "blur", "joint")


def previous(root):
    data = baseline(root)
    archive = read_report(root / "normal_parts_fragment_extent_results.json.xz")
    if tuple(archive["modes"]) != MODES:
        raise ValueError("Unexpected extent control order")
    for name, pairs in data.items():
        for seed, rows in pairs.items():
            study = archive["studies"][name][seed]
            if enable_growth(study["probe"]):
                pairs[seed] = apply(rows, study, "jitter_grow0", LIMIT)
    return data


def audit(rows, study):
    if rows.keys() != study["images"].keys():
        raise ValueError("Incomplete test set")
    if len(study["limits"]) != 2 or not all(
        math.isfinite(x) and x >= 1 for x in study["limits"]
    ):
        raise ValueError("Invalid normal calibration")
    changes = {k: {} for k in RULES}
    for key, (t, masks) in study["images"].items():
        if t != rows[key][0] or masks.keys() - set(RULES):
            raise ValueError("Invalid truth or control")
        for rule, counts in masks.items():
            validate(counts, t)
            if not counts[2]:
                raise ValueError("Empty proposal")
            if not rows[key][2]:
                changes[rule][key] = counts
        if "joint" in masks:
            if not {"blur", "neural"} <= masks.keys():
                raise ValueError("Agreement requires both sources")

            def parts(v):
                return v[1], v[2] - v[1], v[2]

            for i, (a, b, c) in enumerate(
                zip(*(parts(masks[k]) for k in RULES), strict=True)
            ):
                if not max(a, b) <= c <= a + b - int(i == 2):
                    raise ValueError("Invalid overlapping union")
    return {
        rule: {"changes": diff, "metrics": summarize(rows | diff)}
        for rule, diff in changes.items()
    }


def run(root, directory=None):
    data = previous(root)
    report = {}
    archive = (
        {}
        if directory
        else json.loads((root / "normal_parts_pixel_context_results.json").read_text())
    )
    for name, pairs in data.items():
        report[name] = {}
        if directory:
            archive[name] = {}
        for seed, rows in pairs.items():
            if directory:
                archive[name][seed] = json.loads(
                    (directory / f"{name}_{seed}.json").read_text()
                )
            report[name][seed] = {
                "prior": summarize(rows),
                **audit(rows, archive[name][seed]),
            }
    return archive if directory else report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
