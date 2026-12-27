"""Audit agreement checks against two independently trained models."""

import json
import lzma
import sys
from pathlib import Path

from .mobile_agreement import choose
from .mobile_residue_results import describe, pooled, previous, read, replay, validate


def baseline(seed):
    return replay(
        previous(seed), read(Path("normal_parts_mobile_residue.xz"))[seed], "full"
    )


def compare(rows, data, colours, seed, mode="full"):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        _, c = colours[n]
        if rows[n].keys() != r["images"].keys() or rows[n].keys() != c.keys():
            raise ValueError("Image mismatch")
        for k, (truth, evidence, candidates) in r["images"].items():
            validate(rows[n][k], truth)
            if c[k][0] != truth:
                raise ValueError("Different colour reference")
            opts = candidates.copy()
            src = c[k][1]
            if seed in src:
                opts["learned"], opts["narrow"], opts["expanded"] = src[seed]
            if "color" in src:
                opts["color"] = src["color"][0]
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose(
                evidence,
                r["limits"],
                {name: v[1] for name, v in opts.items()},
                rows[n][k][2],
                mode,
            )
            if key in opts:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_mobile_agreement.xz")
    colours = read(Path("normal_parts_colour_support.xz"))
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        eligible = read(Path("normal_parts_mobile_residue.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible.keys():
            raise ValueError("Different mobile collections")
        for mode in (
            "before",
            "fill",
            "isolated",
            "all",
            "pair",
            "closest",
            "raw",
            "narrow",
            "colour",
            "full",
        ):
            out = compare(rows, records[seed], colours, seed, mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in eligible},
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
