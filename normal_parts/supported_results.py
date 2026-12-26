"""Audit where the expansion bound changed the integrated repeated-part fits."""

import json
from pathlib import Path

from .color_distance_results import verify_live
from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def check(old, new, proposals):
    if old.keys() != new.keys() or old.keys() != proposals.keys():
        raise ValueError("Unpaired test photos")
    changed = []
    for key, row in new.items():
        truth, masks = proposals[key]
        validate(row, truth)
        validate(old[key], truth)
        if row == old[key]:
            continue
        strong = masks.get("3_2")
        broad = masks.get("7_-2")
        if (
            not strong
            or not broad
            or broad != old[key][1:]
            or broad[1] <= 2 * strong[1]
        ):
            raise ValueError(f"Unexplained change for {key}")
        changed.append(key)
    return changed


def audit(root):
    baseline = read(root / "normal_parts_trace_live.json.xz")
    baseline["13"] = read(root / "normal_parts_trace_seed13.json.xz")
    proposals = read(root / "normal_parts_slender_results.json.xz")
    proposals["13"] = read(root / "normal_parts_slender_seed13.json.xz")
    live = read(root / "normal_parts_supported_live.json.xz")
    sources = read(root / "normal_parts_trace_sources13.json.xz")
    if set(live) != set(baseline) or set(live) != {"42", "7", "13"}:
        raise ValueError("Incomplete fit set")
    stages = {}
    for mode in ("previous", "texture", "final"):
        rows = {k: [t, *m.get(mode, [0, 0])] for k, (t, m) in sources["images"].items()}
        if mode == "final":
            verify_live(baseline["13"], sources["limits"]["route"], rows)
        stages[mode] = summarize(rows)
    results = {}
    for seed, record in live.items():
        old = baseline[seed]["images"]
        new = record["images"]
        if record["route"] != "repeated" or baseline[seed]["route"] != "repeated":
            raise ValueError("Unexpected route")
        changed = check(old, new, proposals[seed]["images"])
        results[seed] = {
            "changed": changed,
            "before": summarize(old),
            "after": summarize(new),
            "effect": change(old, new),
        }
    return {"stages13": stages, "runs": results}


if __name__ == "__main__":
    print(json.dumps(audit(Path(".")), allow_nan=False))
