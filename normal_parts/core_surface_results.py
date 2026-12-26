"""Reconcile local checks with independent fits and isolate each intervention."""

import argparse
import json
from pathlib import Path

import numpy as np

from .core_inventory_results import summarize as check_views
from .logical_scan_results import summarize
from .overhang_results import run as previous
from .patch_balance_results import read
from .verified_pair_results import validate

MODES = ("before", "clear", "spot", "shadow", "selected")


def compare(prior, stage, live, views):
    limits = stage["limits"]
    peaks = np.asarray(limits["spot"])
    if (
        limits != live["limits"]
        or peaks.shape != (4,)
        or not np.isfinite(peaks).all()
        or (np.diff(peaks) < 0).any()
        or not 0 < limits["dark"] <= 255
    ):
        raise ValueError("Invalid normal calibration")
    if (
        stage["images"].keys() != prior.keys()
        or live["images"].keys() != prior.keys()
        or not live["events"].keys() <= prior.keys()
    ):
        raise ValueError("Missing or unexpected images")
    checks = {"test/" + k for k in prior}
    checks.update(k for k in views if k.startswith("validation/good/"))
    check_views(views, checks)
    rows = {name: prior.copy() for name in MODES}
    for key, (t, h, p) in prior.items():
        truth, maps = live["images"][key]
        validate([truth, *maps.get("before", [0, 0])], t)
        if maps.get("before", [0, 0]) != [h, p]:
            raise ValueError("Prior prediction changed")
        extra = {"before", "selected", "local"}
        independent = {k: v for k, v in maps.items() if k not in extra}
        if stage["images"][key] != [t, independent]:
            raise ValueError("Separate fit disagrees")
        for pair in maps.values():
            validate([t, *pair], t)
        local = maps.get("local", [0, 0])
        for a, b in ([h, p], maps.get("median", [0, 0])):
            if not 0 <= a - local[0] <= b - local[1]:
                raise ValueError("Invalid intersection")
        weak, shortage = live["events"].get(key, [False, False])
        if (
            type(weak) is not bool
            or type(shortage) is not bool
            or ((weak or shortage) and not p)
        ):
            raise ValueError("Invalid routing")
        if weak:
            (changed, margin), (confirmed, confidence) = views["test/" + key]
            if not changed or not 0.5 <= margin < 1:
                raise ValueError("Unexpected count warning")
            if not confirmed or confidence < 0.5:
                rows["clear"][key] = [t, 0, 0]
                rows["spot"][key] = rows["selected"][key] = [t, *local]
        if shortage:
            if "shadow" not in maps or maps["shadow"][0] + h > t:
                raise ValueError("No independent shadow")
            rows["shadow"][key] = rows["selected"][key] = [t, *maps["shadow"]]
        if rows["selected"][key] != [truth, *maps.get("selected", [0, 0])]:
            raise ValueError(f"Integrated prediction differs on {key}")
    return rows


def run(root, *, return_rows=False):
    base = previous(root, root / "normal_parts_overhang_live.json.xz", return_rows=True)
    record = read(root / "normal_parts_core_surface_results.json.xz")
    views = read(root / "normal_parts_core_inventory_results.json.xz")
    checks = read(root / "normal_parts_core_surface_live.json.xz")
    if not checks.keys() == record.keys() == views.keys() == base.keys():
        raise ValueError("Different seeds")
    result = {}
    for seed, products in base.items():
        active = {p for p, (route, _) in products.items() if route == "material"}
        if len(active) != 1 or checks[seed].keys() != active:
            raise ValueError("Unexpected material fits")
        result[seed] = {}
        pooled = {name: {} for name in MODES}
        for product, (route, prior) in products.items():
            variants = dict.fromkeys(MODES, prior)
            if product in active:
                live = checks[seed][product]
                if live["route"] != route:
                    raise ValueError("Changed route")
                variants = compare(prior, record[seed], live, views[seed])
            if return_rows:
                result[seed][product] = route, variants["selected"]
                continue
            result[seed][product] = {k: summarize(v) for k, v in variants.items()}
            for name, rows in variants.items():
                pooled[name].update(
                    {k.replace("/", f"/{product}/", 1): v for k, v in rows.items()}
                )
        if not return_rows:
            result[seed]["overall"] = {k: summarize(v) for k, v in pooled.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(run(Path(".")), allow_nan=False))
