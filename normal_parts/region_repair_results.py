"""Reconcile region and chromatic interventions with the previous inspector."""

import argparse
import json
from pathlib import Path

import numpy as np

from .color_distance_results import verify_live
from .logical_scan_results import summarize
from .memory_results import run as previous
from .patch_balance_results import read
from .verified_pair_results import validate


def inspect(prior, record):
    if prior.keys() != record["images"].keys():
        raise ValueError("Missing or unexpected images")
    for k, (truth, maps) in record["images"].items():
        validate(prior[k], truth)
        for pair in maps.values():
            validate([truth, *pair], prior[k][0])
            if not pair[1]:
                raise ValueError("Empty mask recorded")


def material(prior, record):
    inspect(prior, record)
    modes = ("9", "25", "51", "majority")
    variants = {m: prior.copy() for m in modes}
    for key, (t, maps) in record["images"].items():
        if not maps.keys() & set(modes):
            continue
        if not set(modes + ("local",)) <= maps.keys():
            raise ValueError("Missing material control")
        h, p = maps["local"]
        for m in modes:
            a, b = maps[m]
            if not 0 <= a - h <= b - p:
                raise ValueError("Lost material evidence")
            if [h, p] == prior[key][1:]:
                variants[m][key] = [t, a, b]
    return {"before": prior, **variants, "selected": variants["51"]}


def mobile(prior, record, enlargement):
    inspect(prior, record)
    inspect(prior, enlargement)
    maximum = np.asarray(record["limits"]["max"])
    if maximum.shape != (3,) or not np.isfinite(maximum).all() or maximum.min() <= 0:
        raise ValueError("Invalid normal color limits")
    variants = {
        f"{f}_{g}_{c}": prior.copy()
        for f in (1.0, 1.25, 1.5, 2.0)
        for g in (0.4, 0.6)
        for c in (2, 3, 4)
    }
    selected = prior.copy()
    for k, (truth, maps) in record["images"].items():
        for name, pair in maps.items():
            if name not in variants:
                raise ValueError("Unexpected color threshold")
            variants[name][k] = [truth, *pair]
        if "extended" not in enlargement["images"][k][1]:
            selected[k] = variants["1.5_0.6_3"][k]
    return {"before": prior, **variants, "selected": selected}


def run(root, live=None, *, return_rows=False):
    base = previous(root, root / "normal_parts_memory_live.json.xz", return_rows=True)
    records = read(root / "normal_parts_region_repair_results.json.xz")
    enlarged = read(root / "normal_parts_magnified_parts_results.json.xz")
    checks = read(live) if live else None
    if base.keys() != records.keys() or (live and checks.keys() != base.keys()):
        raise ValueError("Different seeds")
    result = {}
    for s, products in base.items():
        active = {
            p for p, (route, _) in products.items() if route in ("material", "mobile")
        }
        if records[s].keys() != active or (live and checks[s].keys() != active):
            raise ValueError("Missing active route")
        result[s] = {}
        pooled = {}
        for p, (route, prior) in products.items():
            if route == "material":
                variants = material(prior, records[s][p])
            elif route == "mobile":
                variants = mobile(prior, records[s][p], enlarged[s][p])
            else:
                variants = {"selected": prior}
            rows = variants["selected"]
            if live and p in active:
                verify_live(checks[s][p], route, rows)
            if return_rows:
                result[s][p] = route, rows
            else:
                result[s][p] = {k: summarize(v) for k, v in variants.items()}
                pooled.update({k.replace("/", f"/{p}/", 1): v for k, v in rows.items()})
        if len(products) > 1 and not return_rows:
            result[s]["overall"] = summarize(pooled)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    print(json.dumps(run(Path("."), parser.parse_args().live), allow_nan=False))
