"""Compare spatial support with peak detection on fixed inspector outputs."""

import json
from math import isfinite
from pathlib import Path

from .anchor_progress import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate


def replay(old, data, reference=None):
    if old.keys() != data["images"].keys():
        raise ValueError("Incomplete coverage")
    limits = data["limits"]
    if set(limits) != {"peak", "mass", "joint", "stable"}:
        raise ValueError("Missing controls")
    for mode, limit in limits.items():
        if not isfinite(limit) or limit < 0:
            raise ValueError("Invalid threshold")
        if mode != "stable" and limit != max(row[mode] for row in data["validation"]):
            raise ValueError("Calibration changed")
    result = {mode: old.copy() for mode in limits}
    for k, (values, rows) in data["images"].items():
        if rows.keys() != limits.keys():
            raise ValueError("Incomplete predictions")
        if reference is not None:
            t, masks = reference["images"][k]
            if rows["stable"] != [t, *masks.get("stable", [0, 0])]:
                raise ValueError("Control mismatch")
        for mode, row in rows.items():
            validate(row, old[k][0])
            strength = values["peak" if mode == "stable" else mode]
            if not isfinite(strength) or (strength > limits[mode]) != bool(row[2]):
                raise ValueError("Inconsistent warning")
            if not old[k][2]:
                result[mode][k] = row
    return result


def progress(root):
    base, _ = compare(root)
    reference = read(root / "normal_parts_patch_balance_results.json.xz")
    archive = read(root / "normal_parts_patch_mass.json.xz")
    if set(archive) != {"42", "7", "13", "31"}:
        raise ValueError("Missing patch fit")
    out = {}
    for seed, record in base.items():
        old = record["images"]
        out[seed] = {}
        for start, data in archive.items():
            control = reference[start]["screw_bag"] if start in reference else None
            modes = replay(old, data, control)
            out[seed][start] = {
                key: {
                    "metrics": summarize(rows),
                    "changes": {k: r for k, r in rows.items() if old[k] != r},
                }
                for key, rows in modes.items()
            }
    return out


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
