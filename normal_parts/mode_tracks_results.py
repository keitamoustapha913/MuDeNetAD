"""Measure refinements only on collections with enclosed variant patches."""

import json
import lzma
import sys
from pathlib import Path

from .ingredient_results import augment, baseline, describe, pooled, read
from .verified_pair_results import validate


def previous(seed):
    rows, control = baseline(seed)
    return augment(
        rows,
        control,
        read(Path("normal_parts_ingredient.xz"))[seed],
        "region_0.5_False",
    )


def replay(rows, control, records, key):
    if set(records) != {name for name, r in control.items() if r is not None}:
        raise ValueError("Different variant collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in records.items():
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different photo coverage")
        for k, (truth, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if key in opts:
                out[n][k] = [truth, *opts[key]]
                validate(out[n][k], truth)
    return out


if __name__ == "__main__":
    path = Path("normal_parts_mode_tracks.xz")
    control = read(Path("normal_parts_mode_islands.xz"))
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        if len(sys.argv) > 1:
            data[seed] = read(Path(sys.argv[1]) / f"{seed}.xz")
        for key in (
            "before",
            "missing",
            "displaced",
            "both",
            "fixed",
            "expanded",
            "color",
            "neural",
            "either",
            "agree",
            "clear",
            "confirm",
            "tint",
        ):
            new = (
                rows
                if key == "before"
                else replay(rows, control[seed], data[seed], key)
            )
            print(seed, key, describe(pooled(new)), describe(new["juice_bottle"]))
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
