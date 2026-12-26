"""Compare shape changes across training starts without reading image content."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate


def accept(area, size, overlap, policy):
    if not overlap:
        return False
    if policy == "grow":
        return size > area and 2 * overlap >= area
    if policy == "trim":
        return size < area and 2 * overlap >= size
    if policy == "both":
        return 2 * overlap >= min(area, size)
    if policy == "close":
        return 3 * overlap >= area + size
    raise ValueError("Unknown acceptance rule")


def replay(old, records, seed, cutoff, policy):
    if records.keys() != old.keys():
        raise ValueError("Unpaired predictions")
    new = old.copy()
    for k, data in records.items():
        if not data:
            continue
        if data.keys() != {"42", "7", "13", "31"}:
            raise ValueError("Unpaired outline models")
        t, h, area = old[k]
        hit, size, overlap = data[seed][cutoff]
        validate([t, hit, size], t)
        if (
            not 0 <= overlap <= min(h, hit) + min(area - h, size - hit)
            or overlap < h + hit - t
        ):
            raise ValueError("Inconsistent region intersection")
        if accept(area, size, overlap, policy):
            new[k] = [t, hit, size]
    return new


def evaluate(root):
    base = read(root / "normal_parts_abundance_live.json.xz")
    records = read(root / "normal_parts_prompt_outline.json.xz")
    if set(records) != {"42", "7"} or records.keys() != base.keys():
        raise ValueError("Missing pipeline fits")
    out = {}
    for s, record in base.items():
        old = record["images"]
        out[s] = {}
        for seed in ("42", "7", "13", "31"):
            for cutoff in ("0.25", "0.5", "0.75"):
                for policy in ("grow", "trim", "both", "close"):
                    rows = replay(old, records[s], seed, cutoff, policy)
                    out[s][f"{seed}_{cutoff}_{policy}"] = {
                        "scores": summarize(rows),
                        "changes": compare(old, rows),
                    }
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
