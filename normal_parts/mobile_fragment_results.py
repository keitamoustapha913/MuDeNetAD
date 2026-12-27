"""Measure the contribution of unexplained neural fragments across both runs."""

import json
import lzma
import sys
from pathlib import Path

from .mobile_fragment import choose, limits_from
from .motif_zoom_results import baseline, compare, describe, pooled, read, validate


def previous(seed):
    return compare(baseline(seed), read(Path("normal_parts_motif_zoom.xz"))[seed])


def replay(rows, data, mode="full"):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        limits = limits_from(r["cal"], r["radius"])
        for k, (truth, stats, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if bool(opts) != (stats[0] >= r["radius"] ** 2 / 2):
                raise ValueError("Missing or unexpected fragment")
            if opts and opts["raw"][1] != stats[0]:
                raise ValueError("Fragment area mismatch")
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose(stats, limits, rows[n][k][2], mode)
            if key and opts[key][1]:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_mobile_fragment.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        eligible = read(Path("normal_parts_mobile_copy.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible.keys():
            raise ValueError("Different mobile collections")
        for mode in (
            "before",
            "dim",
            "spare",
            "raw",
            "padded",
            "broad",
            "narrow",
            "full",
        ):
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
