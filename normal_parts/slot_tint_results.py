"""Audit whether foreground context distinguishes stains from extra parts."""

import json
import lzma
import sys
from pathlib import Path

from .slot_boundary_results import describe, pooled, previous, read, replay, validate


def baseline(seed):
    rows, eligible = previous(seed)
    return replay(
        rows, read(Path("normal_parts_slot_boundary.xz"))[seed], eligible
    ), eligible


def refine(rows, data, eligible, mode="internal"):
    if data.keys() != eligible.keys():
        raise ValueError("Different recurring collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if r is None or rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        for k, (truth, opts) in r["images"].items():
            validate(rows[n][k], truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            if mode in opts and rows[n][k][2] > opts[mode][1]:
                out[n][k] = [truth, *opts[mode]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_slot_tint.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows, eligible = baseline(seed)
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        for mode in ("before", "unrestricted", "internal"):
            out = refine(rows, records[seed], eligible, mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in eligible},
            )
            if mode == "internal":
                print(
                    [
                        (k, v)
                        for n in eligible
                        for k, v in out[n].items()
                        if v != rows[n][k]
                    ]
                )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
