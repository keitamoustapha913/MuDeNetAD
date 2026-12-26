"""Reconcile connected neural density additions with earlier bag warnings."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .outline_edge_results import subset
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def evaluate(root):
    base = read(root / "normal_parts_trim_live.json.xz")
    records = read(root / "normal_parts_density_extension.json.xz")
    raw = read(root / "normal_parts_patch_density.json.xz")
    if (
        set(base) != {"42", "7"}
        or base.keys() != records.keys()
        or base.keys() != raw.keys()
    ):
        raise ValueError("Missing paired fits")
    result = {}
    for s, record in base.items():
        old = record["images"]
        if not old.keys() == records[s].keys() == raw[s]["images"].keys():
            raise ValueError("Missing density photos")
        variants = {
            f"{kind}{rule}": old.copy()
            for kind in ("1_0", "3_0", "7_0", "7_0.5")
            for rule in ("", "_majority", "_larger")
        }
        for k, maps in records[s].items():
            for mode, proposal in maps.items():
                key = "_".join(mode.split("_")[:2])
                if not old[k][2] or proposal != maps[key]:
                    raise ValueError("Invalid extension")
                validate(proposal, old[k][0])
                subset(old[k], proposal)
                _, h, p = old[k]
                a, b = raw[s]["images"][k][1][key]
                if not 0 <= a + h - proposal[1] <= b + p - proposal[2]:
                    raise ValueError("Unavailable pixels")
                variants[mode][k] = proposal
        result[s] = {
            m: {
                "scores": summarize(rows),
                "changes": compare(old, rows),
                "effect": change(old, rows),
            }
            for m, rows in variants.items()
        }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
