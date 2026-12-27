"""Replay residual texture predictions for mobile inventories."""

import json
import lzma
import sys
from pathlib import Path

from .mobile_residue import choose
from .stable_outline_results import baseline, compare, describe, pooled, read, validate


def previous(seed):
    return compare(
        baseline(seed), read(Path("normal_parts_stable_outline.xz"))[seed], "replace"
    )


def replay(rows, data, mode):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if n not in rows or rows[n].keys() != r["images"].keys():
            raise ValueError("Image mismatch")
        for k, (truth, opts) in r["images"].items():
            validate(rows[n][k], truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose({name: v[1] for name, v in opts.items()}, rows[n][k][2], mode)
            if key in opts:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_mobile_residue.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        eligible = read(Path("normal_parts_mobile_extent.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible.keys():
            raise ValueError("Different mobile collections")
        for mode in (
            "before",
            "local",
            "net",
            "union",
            "closed",
            "core",
            "dense",
            "detached",
            "full",
        ):
            out = replay(rows, records[seed], mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in eligible},
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
