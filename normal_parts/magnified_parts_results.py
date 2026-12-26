"""Evaluate enlarged component masks as replacements or fallback predictions."""

import argparse
import json
import math
from pathlib import Path

from .island_refit_results import expected_rows
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate

MODES = ("area", "selected", "guarded", "extended")


PAIR = ("paired", "intersection", "union", "projected")


def verify_pair(masks, old):
    if {k: v for k, v in masks.items() if k in MODES} != old:
        raise ValueError("Primary prediction changed")
    if not any(k in masks for k in PAIR):
        return
    if (
        not set(PAIR) <= masks.keys()
        or masks.get("guarded") != masks["paired"]
        or masks.get("extended") != masks["projected"]
    ):
        raise ValueError("Invalid paired proposal")
    h, p = masks["intersection"]
    b, a = masks["paired"]
    d, c = masks["union"]
    if not (0 <= b - h <= a - p and 0 <= d - b <= c - a and 2 * p > c):
        raise ValueError("Inconsistent agreement")


def compare(prior, record, *, paired=False, reference=None):
    rows = {
        key: prior.copy()
        for name in (MODES + PAIR if paired else MODES)
        for key in (name, "fallback_" + name, "larger_" + name)
    }
    rows["before"] = prior
    if record is None:
        return rows
    limits = record["limits"]
    if set(limits) != {"validation", "training", "area"} or not all(
        math.isfinite(x) and x >= 0 for x in limits.values()
    ):
        raise ValueError("Invalid normal calibration")
    if record["images"].keys() != prior.keys():
        raise ValueError("Changed test set")
    for k, (truth, masks) in record["images"].items():
        validate(prior[k], truth)
        if paired:
            if reference["limits"] != limits or reference["images"][k][0] != truth:
                raise ValueError("Changed reference")
            verify_pair(masks, reference["images"][k][1])
        for name, pair in masks.items():
            validate([truth, *pair], truth)
            if name not in (MODES + PAIR if paired else MODES) or not pair[1]:
                raise ValueError("Invalid proposal")
            rows[name][k] = [truth, *pair]
            if pair[1] > prior[k][2]:
                rows["larger_" + name][k] = [truth, *pair]
            if not prior[k][2]:
                rows["fallback_" + name][k] = [truth, *pair]
        h, p = masks.get("guarded", [0, 0])
        for name in ("selected", "extended"):
            a, b = masks.get(name, [0, 0])
            if not 0 <= a - h <= b - p:
                raise ValueError("Guarded pixels escaped proposal")
    return rows


def run(root, archive, *, paired=False):
    reference = (
        read(root / "normal_parts_magnified_parts_results.json.xz") if paired else {}
    )
    raw = {} if archive.is_dir() else read(archive)
    reports = {}
    pooled = {}
    eligible = {}
    for s, p, route, modes in expected_rows(root):
        record = None
        if route == "mobile":
            eligible.setdefault(s, set()).add(p)
            if archive.is_dir():
                raw.setdefault(s, {})[p] = read(archive / f"{p}-{s}.json.xz")
            record = raw[s][p]
            if record is None:
                raise ValueError("Missing mobile fit")
        variants = compare(
            modes.get("detail", modes["island"]),
            record,
            paired=paired,
            reference=reference.get(s, {}).get(p),
        )
        reports.setdefault(s, {})[p] = {m: summarize(v) for m, v in variants.items()}
        for name, v in variants.items():
            pooled.setdefault(s, {}).setdefault(name, {}).update(
                {k.replace("/", f"/{p}/", 1): c for k, c in v.items()}
            )
    if {s: set(products) for s, products in raw.items()} != eligible:
        raise ValueError("Unexpected mobile fits")
    for s, variants in pooled.items():
        reports[s]["overall"] = {m: summarize(v) for m, v in variants.items()}
    return raw if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path("normal_parts_magnified_parts_results.json.xz"),
    )
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, paired=args.paired),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
