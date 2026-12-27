"""Measure the contribution of missing endpoint projections across both runs."""

import json
import lzma
import sys
from pathlib import Path

from .mobile_glare_results import baseline, compare, describe, pooled, read, validate
from .mobile_tip import choose


def previous(seed):
    return compare(baseline(seed), read(Path("normal_parts_mobile_glare.xz"))[seed])


def replay(rows, data, mode="box"):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        for k, (truth, stats, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if bool(opts) != bool(stats and stats[0] > r["limit"]):
                raise ValueError("Missing or unexpected projection")
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose(
                stats, r["limit"], r["tolerance"], r["expected"][0], rows[n][k][2], mode
            )
            if key:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_mobile_tip.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        eligible = read(Path("normal_parts_mobile_glare.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible.keys():
            raise ValueError("Different mobile collections")
        for mode in (
            "before",
            "distance",
            "both",
            "wide",
            "light",
            "circle",
            "square",
            "box",
        ):
            out = replay(rows, records[seed], mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in eligible},
            )
            if mode == "box":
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
