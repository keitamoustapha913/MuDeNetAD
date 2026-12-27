"""Audit complementary length predictions at the moving-motif stage."""

import json
import lzma
import sys
from pathlib import Path

from .mobile_extent import choose
from .region_surface_results import describe, pooled, previous, read, replay, validate


def baseline(seed):
    return replay(
        previous(seed), read(Path("normal_parts_region_surface.xz"))[seed], "full"
    )


def compare(rows, data, mode):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if n not in rows or rows[n].keys() != r["images"].keys():
            raise ValueError("Image mismatch")
        for k, (truth, scores, opts) in r["images"].items():
            validate(rows[n][k], truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose(scores, mode)
            if key in opts:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_mobile_extent.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        eligible = read(Path("normal_parts_motif_space.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible.keys():
            raise ValueError("Different mobile collections")
        for mode in ("before", "raw", "aligned", "anchor", "contrast", "full"):
            out = compare(rows, records[seed], mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in eligible},
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
