"""Recount missing-part outlines and verify that alarm gates were held fixed."""

import json
from pathlib import Path

from .role_ownership import METHODS, summary


def audit(row, previous):
    if row is None:
        if "vacancy" in previous:
            raise ValueError("Missing eligible product")
        return
    limits = row["limits"]
    if set(limits) != set(METHODS) or len(set(limits.values())) != 1:
        raise ValueError("Presence calibration changed")
    for truth, masks in row["images"].values():
        if set(masks) != set(METHODS):
            raise ValueError("Missing outline")
        hits, area, score = masks["calibrated"]
        for h, p, v in masks.values():
            if v != score or not 0 <= v <= 1:
                raise ValueError("Presence score changed")
            if not (
                0 <= h <= min(p, hits, truth)
                and h <= p <= area
                and p - h <= area - hits
            ):
                raise ValueError("Outline counts inconsistent with clipping")


def verify(root):
    data = json.loads((root / "normal_parts_role_ownership_results.json").read_text())
    reference = json.loads(
        (root / "normal_parts_role_sharpness_results.json").read_text()
    )
    controls = json.loads((root / "normal_parts_role_choice_results.json").read_text())
    if data.keys() != reference.keys():
        raise ValueError("Invalid seed coverage")
    result = {}
    for seed, rows in data.items():
        old = reference[seed]["positions"]
        if rows.keys() != old.keys():
            raise ValueError("Invalid product coverage")
        for name, row in rows.items():
            audit(row, old[name])
            if row is not None:
                before = controls[seed][name]["vacancy"]["images"]
                if {k: v[0] for k, v in row["images"].items()} != {
                    k: v[0] for k, v in before.items()
                }:
                    raise ValueError("Changed candidates or annotations")
        result[seed] = summary(rows)
        for name, methods in result[seed].items():
            if methods and methods["calibrated"] != old[name]["vacancy"]["calibrated"]:
                raise ValueError("Baseline results changed")
    return result


if __name__ == "__main__":
    print(json.dumps(verify(Path(".")), allow_nan=False, indent=2))
