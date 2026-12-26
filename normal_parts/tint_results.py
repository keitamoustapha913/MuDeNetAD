"""Check whether changes in a varying material justify a larger mask."""

import argparse
import json
import math
from pathlib import Path

from .color_distance_results import verify_live
from .imprint_results import run as previous
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate

MODES = ("before", "unrestricted", "present", "faint", "broad")


def subset(inner, outer):
    h, p = inner
    a, b = outer
    if not 0 <= a - h <= b - p:
        raise ValueError("Inconsistent nested support")


def compare(prior, record):
    limits = record["limits"]
    if (
        type(limits["area"]) is not int
        or limits["area"] <= 0
        or len(limits["max"]) != 3
        or not all(math.isfinite(x) and x >= 0 for x in limits["max"])
    ):
        raise ValueError("Invalid normal support")
    if prior.keys() != record["images"].keys():
        raise ValueError("Incomplete color evaluation")
    rows = {mode: prior.copy() for mode in MODES}
    for key, (t, masks) in record["images"].items():
        validate(prior[key], t)
        for pair in masks.values():
            validate([t, *pair], prior[key][0])
        for name in ("full", "weak", "strong"):
            if "both_" + name in masks and masks["both_" + name] != masks.get(name):
                raise ValueError("Different calibrated masks")
        subset(masks.get("strong", [0, 0]), masks.get("weak", [0, 0]))
        subset(masks.get("weak", [0, 0]), masks.get("full", [0, 0]))
        expected = (
            "both_full" in masks
            and masks.get("weak", [0, 0])[1] > 0.75 * masks["full"][1]
        )
        if expected != ("unrestricted" in masks) or (
            expected and masks["unrestricted"] != masks["full"]
        ):
            raise ValueError("Invalid coverage check")
        if masks.keys() & {"present", "faint", "broad"}:
            if (
                not {"present", "faint", "broad", "unrestricted"} <= masks.keys()
                or masks["present"] != masks["unrestricted"]
            ):
                raise ValueError("Incomplete material check")
            subset(masks["present"], masks["faint"])
            subset(masks["faint"], masks["broad"])
        for name in MODES[1:]:
            if name in masks:
                rows[name][key] = [t, *masks[name]]
    return rows


def run(root, live=None, *, return_rows=False):
    base = previous(root, root / "normal_parts_imprint_live.json.xz", return_rows=True)
    records = read(root / "normal_parts_tint_results.json.xz")
    active = read(root / "normal_parts_imprint_live.json.xz")
    checks = read(live) if live else None
    if records.keys() != base.keys() or (live and checks.keys() != base.keys()):
        raise ValueError("Different seeds")
    result = {}
    for s, products in base.items():
        if records[s].keys() != active[s].keys() or (
            live and checks[s].keys() != active[s].keys()
        ):
            raise ValueError("Different active fits")
        pooled = {name: {} for name in MODES}
        result[s] = {}
        for p, (route, prior) in products.items():
            variants = dict.fromkeys(MODES, prior)
            if p in active[s]:
                variants = compare(prior, records[s][p])
                if live:
                    verify_live(checks[s][p], route, variants["faint"])
            if return_rows:
                result[s][p] = route, variants["faint"]
                continue
            result[s][p] = {name: summarize(rows) for name, rows in variants.items()}
            for name, rows in variants.items():
                pooled[name].update(
                    {k.replace("/", f"/{p}/", 1): v for k, v in rows.items()}
                )
        if not return_rows:
            result[s]["overall"] = {
                name: summarize(rows) for name, rows in pooled.items()
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    print(json.dumps(run(Path("."), parser.parse_args().live), allow_nan=False))
