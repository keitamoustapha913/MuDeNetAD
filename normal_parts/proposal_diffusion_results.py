"""Measure refinements only where an enlarged part provided the old prediction."""

import json
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect


def compare(prior, stage, reference):
    inspect(prior, stage)
    inspect(prior, reference)
    if stage["limits"] != reference["limits"]:
        raise ValueError("Calibration changed")
    variants = {
        name: prior.copy()
        for name in ("common", "projection", "diffuse", "trim", "confirmed", "selected")
    }
    for k, (truth, maps) in stage["images"].items():
        if maps.get("extended") != reference["images"][k][1].get("extended"):
            raise ValueError("Original proposal changed")
        if not maps:
            continue
        if ("confirmed" in maps) != ("selected" in maps):
            raise ValueError("Unpaired confirmation")
        if maps.keys() - {"selected", "confirmed"} != {
            "common",
            "extended",
            "diffuse",
            "projection",
            "trim",
        }:
            raise ValueError("Incomplete proposals")
        for mode in ("projection", "diffuse", "trim"):
            for (a, b), (c, d) in (
                (maps["common"], maps[mode]),
                (maps[mode], maps["extended"]),
            ):
                if not 0 <= c - a <= d - b:
                    raise ValueError("Inconsistent proposal bounds")
        for smaller, larger in (
            ("confirmed", "extended"),
            ("selected", "trim"),
            ("selected", "confirmed"),
        ):
            a, b = maps.get(smaller, [0, 0])
            c, d = maps.get(larger, [0, 0])
            if not 0 <= c - a <= d - b:
                raise ValueError("Invalid confirmed pixels")
        if prior[k][2] == maps["extended"][1]:
            if prior[k][1:] != maps["extended"]:
                raise ValueError("Ambiguous proposal area")
            for mode, rows in variants.items():
                rows[k] = [truth, *maps.get(mode, [0, 0])]
    return {"before": prior, **variants}


def run(root):
    live = read(root / "normal_parts_region_repair_live.json.xz")
    reference = read(root / "normal_parts_magnified_parts_results.json.xz")
    stages = read(root / "normal_parts_proposal_diffusion_results.json.xz")
    if stages.keys() != reference.keys():
        raise ValueError("Missing fit")
    result = {}
    for seed, stage in stages.items():
        (product,) = [name for name, v in live[seed].items() if v["route"] == "mobile"]
        variants = compare(
            live[seed][product]["images"], stage, reference[seed][product]
        )
        result[seed] = {name: summarize(rows) for name, rows in variants.items()}
    return result


if __name__ == "__main__":
    print(json.dumps(run(Path(".")), allow_nan=False))
