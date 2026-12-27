"""Measure the contribution of aligned surface profiles across both runs."""

import json
import lzma
import sys
from pathlib import Path

from .mobile_fragment_results import describe, pooled, previous, read, replay, validate
from .mobile_glare import choose, limits_from


def baseline(seed):
    return replay(previous(seed), read(Path("normal_parts_mobile_fragment.xz"))[seed])


def compare(rows, data, mode="full"):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        limits = limits_from(r["cal"])
        for k, (truth, stats, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if set(stats) != set(limits) or set(opts) != {
                key for key, v in stats.items() if v > limits[key]
            }:
                raise ValueError("Missing or unexpected profile")
            for pairs in opts.values():
                if len(pairs) != 3:
                    raise ValueError("Missing profile extent")
                for pair in pairs:
                    validate([truth, *pair], truth)
            decision = choose(stats, limits, rows[n][k][2], mode)
            if decision:
                key, fraction = decision
                out[n][k] = [truth, *opts[key][(0.2, 0.35, 0.5).index(fraction)]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_mobile_glare.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        eligible = read(Path("normal_parts_mobile_fragment.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible.keys():
            raise ValueError("Different mobile collections")
        for mode in ("before", "mean", "low", "high", "full"):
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
