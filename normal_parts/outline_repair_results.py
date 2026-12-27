"""Measure the contribution of contour prediction across both runs."""

import json
import lzma
import sys
from pathlib import Path

from .mobile_tip_results import describe, pooled, previous, read, replay, validate
from .outline_repair import choose


def baseline(seed):
    return replay(previous(seed), read(Path("normal_parts_mobile_tip.xz"))[seed])


def compare(rows, data, mode="full"):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        for k, (truth, touched, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if opts and set(opts) != {
                "linear2",
                "linear3",
                "linearplain",
                "learned2",
                "learned3",
                "learnedplain",
                "fixed",
            }:
                raise ValueError("Incomplete contour predictions")
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose(
                {name: v[1] for name, v in opts.items()}, touched, rows[n][k][2], mode
            )
            if key:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_outline_repair.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        eligible = {
            n
            for n, record in read(Path("normal_parts_stable_outline.xz"))[seed].items()
            if record["report"] is not None
        }
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible:
            raise ValueError("Different outline collections")
        for mode in (
            "before",
            "unguarded",
            "fixed",
            "linearplain",
            "linear2",
            "learned2",
            "learnedplain",
            "learned3",
            "edge",
            "full",
        ):
            out = compare(rows, records[seed], mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in eligible},
            )
            if mode == "full":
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
