"""Measure the extra coverage from the learned outline beyond fine color alone."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .prompt_color_results import replay
from .repair_audit import change
from .verified_pair_results import validate


def evaluate(root):
    base = read(root / "normal_parts_abundance_live.json.xz")
    single = read(root / "normal_parts_prompt_color.json.xz")
    both = read(root / "normal_parts_prompt_extension.json.xz")
    if (
        set(base) != {"42", "7"}
        or base.keys() != both.keys()
        or base.keys() != single.keys()
    ):
        raise ValueError("Unexpected seeds")
    result = {}
    for seed, record in base.items():
        old = record["images"]
        control = replay(old, single[seed], "0", "color")
        if old.keys() != both[seed].keys():
            raise ValueError("Unexpected images")
        result[seed] = {}
        for name in ("42", "7", "13", "31"):
            for level in ("0.5", "0.75"):
                mode = f"{name}_{level}"
                new = {}
                for k, options in both[seed].items():
                    t, h, p = control[k]
                    if options.get("fine", old[k]) != control[k]:
                        raise ValueError("Different fine color control")
                    row = options[mode] if options else old[k]
                    validate(row, t)
                    if not 0 <= row[1] - h <= row[2] - p:
                        raise ValueError("Expected expansion")
                    new[k] = row
                result[seed][mode] = {
                    "scores": summarize(new),
                    "changes": compare(old, new),
                    "effect": change(old, new),
                    "extra": change(control, new),
                }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
