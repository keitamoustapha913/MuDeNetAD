"""Isolate outline quality by keeping the original thin-object triggers fixed."""

import json
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def replay(old, slender, calibrated, area):
    if old.keys() != slender.keys() or old.keys() != calibrated.keys():
        raise ValueError("Unpaired calibration records")
    result = old.copy()
    for key, row in old.items():
        t, masks = slender[key]
        truth, pred = calibrated[key]
        validate(row, t)
        if truth != t or masks.get("7_-2") != pred.get("fixed_7"):
            raise ValueError(f"Different fitted network or reference at {key}")
        if masks.get("3_2", [0, 0])[1] > area / 2 and masks.get("7_-2") == row[1:]:
            chosen = [t, *pred.get("chosen_7", [0, 0])]
            validate(chosen, t)
            result[key] = chosen
    return result


def audit(root):
    live = read(root / "normal_parts_trace_live.json.xz")
    live["13"] = read(root / "normal_parts_trace_seed13.json.xz")
    slender = read(root / "normal_parts_slender_results.json.xz")
    slender["13"] = read(root / "normal_parts_slender_seed13.json.xz")
    sizes = {
        s: r["limits"]["shape"]["area"]
        for s, r in read(root / "normal_parts_insert_outline_results.json.xz").items()
    }
    sizes["13"] = read(root / "normal_parts_trace_sources13.json.xz")["limits"]["area"]
    records = read(root / "normal_parts_calibrated_insert.json.xz")
    reports = {}
    for seed, source in live.items():
        prior = source["images"]
        data = records[seed]
        rows = replay(prior, slender[seed]["images"], data["images"], sizes[seed])
        reports[seed] = {
            "threshold": data["limits"]["threshold"],
            "practice": max(data["limits"]["practice"]),
            "after": summarize(rows),
            "effect": change(prior, rows),
        }
    return reports


if __name__ == "__main__":
    print(json.dumps(audit(Path(".")), allow_nan=False))
