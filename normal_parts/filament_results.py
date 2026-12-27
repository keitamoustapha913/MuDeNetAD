"""Replay shared neural fallback predictions only on photographs with no warning."""

import json
import lzma
import sys
from math import isfinite
from pathlib import Path

from .abundance_progress import verified_rows
from .agreement_stability import estimate
from .branch_results import recount
from .core_results import GROUPS, baseline, update
from .filament import confident
from .independent_results import brief
from .repair_audit import change
from .substance_results import combine, read, summarize
from .verified_pair_results import validate


def products(seed):
    root = Path(".")
    rows = verified_rows(root)[0]["42"].copy()
    rows["breakfast_box"] = read(root / "normal_parts_split_live_42.json.xz")["images"]
    ref, branches, previous, _ = baseline(seed)
    updates = update(
        ref, previous, read(root / f"normal_parts_core_local_{seed}.json.xz")["data"], 0
    )
    idx = 0 if seed == 42 else len(GROUPS) - 1
    group = GROUPS[[idx]]
    bags = {
        k: (
            recount(v, branches[k], group, None)
            if k in branches
            else estimate(v, group)
        )[0].tolist()
        for k, v in ref.items()
    }
    for k, changes in updates.items():
        for ids, counts in changes:
            if idx in ids:
                bags[k] = counts
    rows["screw_bag"] = bags
    return rows


def replay(old, record, mode):
    if mode not in (0, 1, "intersection", "union", "supported", "extend", "confident"):
        raise ValueError("Unknown combination")
    if old.keys() != record["images"].keys():
        raise ValueError("Coverage mismatch")
    limits = record["limits"]
    if len(limits) != 2 or not all(isfinite(x) and x >= 0 for x in limits):
        raise ValueError("Invalid limits")
    result = old.copy()
    for key, (scores, a, b, shared) in record["images"].items():
        t, _, p = old[key]
        for counts in (a, b, shared):
            validate(counts, t)
        union = combine(a, b, shared)
        if not all(isfinite(s) and s >= 0 for s in scores):
            raise ValueError("Invalid proposal score")
        active = [s > l for s, l in zip(scores, limits, strict=True)]
        if p:
            continue
        if mode == "confident":
            if confident(scores, [a[2], b[2]], limits, shared[2]):
                result[key] = union
        elif mode in (0, 1):
            if active[mode]:
                result[key] = (a, b)[mode]
        elif mode in ("supported", "extend") and any(active) and shared[2]:
            result[key] = (
                union if all(active) or mode == "extend" else (a if active[0] else b)
            )
        elif all(active) and shared[2]:
            result[key] = shared if mode == "intersection" else union
    return result


def pooled(products):
    return {
        k.replace("/", f"/{name}/", 1): v
        for name, rows in products.items()
        for k, v in rows.items()
    }


if __name__ == "__main__":
    data = Path("normal_parts_filament.json.xz")
    if len(sys.argv) > 1:
        records = {
            path.name.split(".")[0]: read(path) for path in map(Path, sys.argv[1:])
        }
    else:
        records = read(data)
    if any(
        not rec.get("spatial") or rec["seeds"] != [42, 7] for rec in records.values()
    ):
        raise ValueError("Expected spatial models with starts 42 and 7")
    for seed in [42, 1042]:
        base = products(seed)
        if records.keys() != base.keys():
            raise ValueError("Need all five products")
        print("before", seed, brief(summarize(pooled(base))))
        for mode in (0, 1, "intersection", "union", "supported", "extend", "confident"):
            result = {}
            for name, rows in base.items():
                current = replay(rows, records[name], mode)
                result[name] = current
                print(
                    mode,
                    name,
                    brief(summarize(current)),
                    [k for k in current if current[k] != rows[k]],
                )
                if mode in ("supported", "extend", "confident") and current != rows:
                    print(change(rows, current))
            print(mode, brief(summarize(pooled(result))))
    if len(sys.argv) > 1:
        with lzma.open(data, "wt") as f:
            json.dump(records, f, allow_nan=False)
