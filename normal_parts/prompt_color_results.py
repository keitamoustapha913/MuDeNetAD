"""Check whether color-supported extensions improve on the color control."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def replay(old, records, scale, model):
    if old.keys() != records.keys():
        raise ValueError("Mismatched photographs")
    new = old.copy()
    for k, data in records.items():
        if scale not in data:
            continue
        if data[scale].keys() != {"color", "42", "7", "13", "31"}:
            raise ValueError("Missing color control or model")
        t, h, p = old[k]
        row = data[scale][model]
        full = data[scale]["color"]
        validate(row, t)
        validate(full, t)
        if not (
            0 <= row[1] - h <= row[2] - p and 0 <= full[1] - row[1] <= full[2] - row[2]
        ):
            raise ValueError("Not a nested expansion")
        new[k] = row
    return new


def evaluate(root):
    base = read(root / "normal_parts_abundance_live.json.xz")
    records = read(root / "normal_parts_prompt_color.json.xz")
    if set(base) != {"42", "7"} or records.keys() != base.keys():
        raise ValueError("Unpaired fits")
    out = {}
    for s, record in base.items():
        old = record["images"]
        out[s] = {}
        for scale in ("0", "1", "2"):
            for model in ("color", "42", "7", "13", "31"):
                new = replay(old, records[s], scale, model)
                out[s][f"{scale}_{model}"] = {
                    "scores": summarize(new),
                    "changes": compare(old, new),
                    "structural": change(old, new),
                }
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
