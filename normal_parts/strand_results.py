"""Replay local strand predictions with and without protecting earlier alarms."""

import argparse
import json
import math
from pathlib import Path

from .color_distance_results import verify_live
from .island_segment_results import run as previous
from .logical_scan_results import summarize
from .patch_balance_results import read
from .strand import prefer_local
from .verified_pair_results import validate

MODES = ("before", "replace", "empty", "selected", "alternate")


def compare(prior, record):
    limits = record["limits"]
    pixels = record["pixels"]
    if (
        type(pixels) is not int
        or pixels <= 0
        or limits["turn"] not in (0, 1)
        or type(limits["radius"]) is not int
        or limits["radius"] < 2
        or len(limits["thresholds"]) != 4
        or not all(math.isfinite(x) and x >= 1 for x in limits["thresholds"])
    ):
        raise ValueError("Invalid normal calibration")
    if prior.keys() != record["images"].keys():
        raise ValueError("Incomplete strand evaluation")
    rows = {name: prior.copy() for name in MODES[:-1]}
    for key, (t, masks) in record["images"].items():
        validate(prior[key], t)
        if not masks:
            continue
        if masks.keys() != {"local"}:
            raise ValueError("Unexpected strand output")
        candidate = [t, *masks["local"]]
        validate(candidate, prior[key][0])
        old = prior[key][2]
        if not candidate[2] or max(t, old, candidate[2]) > pixels:
            raise ValueError("Invalid prediction area")
        rows["replace"][key] = candidate
        if not old:
            rows["empty"][key] = candidate
        if prefer_local(old, candidate[2], pixels):
            rows["selected"][key] = candidate
    return rows


def run(root, live=None, *, return_rows=False):
    base = previous(
        root,
        root / "normal_parts_island_segment_results.json.xz",
        root / "normal_parts_segment_live.json.xz",
        return_rows=True,
    )
    records = read(root / "normal_parts_strand_results.json.xz")
    active = {
        p
        for p, v in read(root / "normal_parts_island_surplus_results.json.xz").items()
        if v["layout"] and v["layout"][2] == 2
    }
    checks = read(live) if live else None
    if (
        records.keys() != base.keys() | {"123"}
        or any(v.keys() != active for v in records.values())
        or (
            live
            and (
                checks.keys() != base.keys()
                or any(v.keys() != active for v in checks.values())
            )
        )
    ):
        raise ValueError("Incomplete strand fits")
    result = {}
    for seed, products in base.items():
        pooled = {key: {} for key in MODES}
        result[seed] = {}
        for product, (route, prior) in products.items():
            variants = dict.fromkeys(MODES, prior)
            if product in active:
                variants = compare(prior, records[seed][product])
                variants["alternate"] = compare(prior, records["123"][product])[
                    "selected"
                ]
                if live:
                    verify_live(checks[seed][product], route, variants["selected"])
            if return_rows:
                result[seed][product] = route, variants["selected"]
                continue
            result[seed][product] = {
                key: summarize(rows) for key, rows in variants.items()
            }
            for name, rows in variants.items():
                pooled[name].update(
                    {k.replace("/", f"/{product}/", 1): v for k, v in rows.items()}
                )
        if return_rows:
            continue
        result[seed]["overall"] = {key: summarize(rows) for key, rows in pooled.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    print(json.dumps(run(Path("."), parser.parse_args().live), allow_nan=False))
