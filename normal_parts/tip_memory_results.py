"""Audit the untouched-end reference against the earlier two-end projections."""

import json
from pathlib import Path

from .free_end_results import replay
from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change


def evaluate(root):
    base = read(root / "normal_parts_abundance_live.json.xz")
    earlier = read(root / "normal_parts_free_end.json.xz")
    first = read(root / "normal_parts_tip_memory.json.xz")
    fits = read(root / "normal_parts_tip_memory_pose.json.xz")
    for seed, record in fits.items():
        initial = first[seed]
        if (
            initial["limits"] != record["limits"]
            or initial["validation"] != record["validation"]
            or initial["images"].keys() != record["images"].keys()
        ):
            raise ValueError("Unpaired tip memory rerun")
        for key, (t, maps) in initial["images"].items():
            area, repeat = record["images"][key]
            if area != t or any(repeat[k] != v for k, v in maps.items()):
                raise ValueError("Changed appearance baseline")
    if set(fits) != {"42", "7"} or not fits.keys() == earlier.keys() == base.keys():
        raise ValueError("Unpaired fits")
    result = {}
    for s, record in fits.items():
        old = base[s]["images"]
        proposals = record["images"]
        reference = earlier[s]["images"]
        if proposals.keys() != reference.keys():
            raise ValueError("Unmatched candidate set")
        for k, (t, maps) in proposals.items():
            if (
                maps["both"] != maps["unit_pair"]
                or maps["both"] != reference[k][1]["both"]
                or t != old[k][0]
            ):
                raise ValueError("Different baseline projection")
        val = record["validation"]
        if (
            not val
            or len(val) != len(earlier[s]["validation"])
            or not set(val) <= {0, 1}
        ):
            raise ValueError("Invalid validation pairs")
        out = result[s] = {
            "correct": sum(val),
            "pairs": len(val),
            "limits": record["limits"],
        }
        for mode in ("learned_pair", "unit", "learned", "hull", "nearest", "neighbors"):
            rows = replay(old, proposals, mode)
            out[mode] = {
                "changes": compare(old, rows),
                "scores": summarize(rows),
                "effect": change(old, rows),
            }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
