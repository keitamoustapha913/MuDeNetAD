"""Compare two complete context refits to the original contrast rule."""

import json
import lzma
import sys
from pathlib import Path

from .highlight_context_results import ARCHIVE as CONTROL
from .luster_results import RESULT, baseline, describe, fill_silent, pooled, read
from .verified_pair_results import validate

ARCHIVE = Path("normal_parts_paired_context.json.xz")


def verify(record):
    for truth, options in record["images"].values():
        if not options:
            continue
        if set(options) != {"primary", "secondary", "union", "intersection"}:
            raise ValueError("Incomplete paired proposal")
        for counts in options.values():
            validate([truth, *counts], truth)
        for a, b, i, u in zip(
            *(options[k] for k in ("primary", "secondary", "intersection", "union")),
            strict=True,
        ):
            if i > min(a, b) or a + b - i != u:
                raise ValueError("Inconsistent overlap")
        if not options["intersection"][1]:
            raise ValueError("No confirmation")


def compare(rows, data, original):
    reference = {
        k: fill_silent(v, original[k + "_42"], "soft") for k, v in rows.items()
    }
    print("original", describe(pooled(reference)))
    for offset in (0, 1000):
        for mode in ("primary", "secondary", "intersection", "union"):
            new = {
                k: fill_silent(v, data[f"{k}_{offset}"], mode) for k, v in rows.items()
            }
            if mode == "primary":
                scores = {name: describe(items) for name, items in new.items()}
                targets = (80, 85, 80)
                passed = sum(
                    value > cut
                    for row in scores.values()
                    for value, cut in zip(row[:3], targets, strict=True)
                )
                print("per product", offset, passed, scores)
            changes = [
                (k, key)
                for k, v in new.items()
                for key in v
                if reference[k][key] != v[key]
            ]
            print(
                offset,
                mode,
                describe(pooled(new)),
                describe(new["breakfast_box"]),
                changes,
            )


if __name__ == "__main__":
    rows = baseline(1042)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        data = {
            f"{k}_{s}": read(folder / f"{k}_{s}.xz") for k in rows for s in (0, 1000)
        }
    else:
        data = read(ARCHIVE)
    original = read(RESULT)
    controls = read(CONTROL)["hard"]
    for k in rows:
        rec = data[k + "_0"]
        if rec["limits"] != [original[f"{k}_{s}"]["limits"] for s in (42, 13)]:
            raise ValueError("Calibration did not reproduce")
        for key, (t, v) in rec["images"].items():
            for seed, method in [(42, "primary"), (13, "secondary")]:
                truth, opts = controls[f"{k}_{seed}"]["images"][key]
                if t != truth or (v and v[method] != opts.get("both")):
                    raise ValueError("Different context predictions")
    for record in data.values():
        verify(record)
    for base in (rows, baseline(42)):
        compare(base, data, original)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(data, f, allow_nan=False)
