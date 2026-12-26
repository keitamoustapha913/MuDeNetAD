"""Measure correction, extension and trimming separately for synthesized prompts."""

import json
from pathlib import Path

from .strip_progress import comparison
from .substance_results import combine, read, summarize


def replay(old, proposals):
    if proposals.keys() - old.keys():
        raise ValueError("Unexpected photograph")
    modes = {
        f"{kind}_{level}": old.copy()
        for level in ("0.25", "0.5", "0.75", "0.9")
        for kind in ("replace", "grow", "trim", "agree")
    }
    for k, data in proposals.items():
        if not old[k][2] or set(data) != {"0.25", "0.5", "0.75", "0.9"}:
            raise ValueError("Invalid input or missing threshold")
        larger = None
        for level in ("0.25", "0.5", "0.75", "0.9"):
            proposal, shared = data[level]
            union = combine(old[k], proposal, shared)
            if larger is not None:
                for a, b in zip(larger, data[level], strict=True):
                    if not 0 <= a[1] - b[1] <= a[2] - b[2]:
                        raise ValueError("Invalid threshold ordering")
            larger = data[level]
            if shared[2] == 0:
                continue
            modes["replace_" + level][k] = proposal
            modes["grow_" + level][k] = union
            modes["trim_" + level][k] = shared
            if shared[2] * 2 >= union[2]:
                modes["agree_" + level][k] = proposal
    return modes


def progress(root):
    data = read(root / "normal_parts_paste_prompt.json.xz")
    base = comparison(root)[0]
    if set(data) != {"42", "7", "13", "31"} or any(
        r.keys() != base.keys() for r in data.values()
    ):
        raise ValueError("Missing comparisons")
    return {
        s: {
            n: {m: summarize(rows) for m, rows in replay(old, report[s]).items()}
            for n, report in data.items()
        }
        for s, old in base.items()
    }


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
