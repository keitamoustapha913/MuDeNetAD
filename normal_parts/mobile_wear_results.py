"""Measure the contribution of aligned surface and extension checks."""

import json
import lzma
import sys
from pathlib import Path

from .mobile_wear import choose
from .motif_core_results import baseline, compare, describe, pooled, read, validate


def previous(seed):
    return compare(baseline(seed), read(Path("normal_parts_motif_core.xz"))[seed])


def replay(rows, data, mode="full"):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        expected = r["expected"]
        tol = r["tolerance"]
        cutoff, peak = r["limits"]
        for k, (truth, stats, opts) in r["images"].items():
            validate(rows[n][k], truth)
            strength, colour, pair = stats
            short = max(abs(v - expected[0]) for v in pair) <= tol
            usual = max(abs(v - w) for v, w in zip(pair, expected, strict=True)) <= tol
            active = (short and colour > cutoff) or (usual and strength > peak)
            if set(opts) != ({"tight", "half", "full", "raw"} if active else set()):
                raise ValueError("Different surface candidates")
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose(
                stats,
                expected,
                tol,
                {name: v[1] for name, v in opts.items()},
                rows[n][k][2],
                mode,
            )
            if key and opts[key][1]:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_mobile_wear.xz")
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
        for mode in ("before", "surface", "extension", "raw", "tight", "half", "full"):
            out = replay(rows, records[seed], mode)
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
