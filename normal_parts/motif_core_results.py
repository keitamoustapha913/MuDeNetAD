"""Audit closed motifs against the five-product replay."""

import json
import lzma
import sys
from pathlib import Path

from .mobile_polish_results import (
    describe,
    pooled,
    previous,
    read,
    replay,
    routes,
    validate,
)
from .motif_core import choose, source


def baseline(seed):
    rows = previous(seed)
    return replay(
        rows, read(Path("normal_parts_mobile_polish.xz"))[seed], routes(seed, rows)
    )


def compare(rows, data, mode="full"):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        for k, (truth, stats, opts) in r["images"].items():
            validate(rows[n][k], truth)
            kind = source(stats, r["limits"])
            expected = set()
            if kind == "small":
                expected = {"fixed", "wide", "learned", "expanded", "margin"}
            elif kind:
                expected = {"whole", "inner", "learned", "loose", "bright", "partial"}
            if opts.keys() != expected:
                raise ValueError("Unexpected motif candidates")
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose(
                stats,
                r["limits"],
                r["size"],
                {name: v[1] for name, v in opts.items()},
                rows[n][k][2],
                mode,
            )
            if key and opts[key][1]:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_motif_core.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        eligible = read(Path("normal_parts_motif_zoom.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible.keys():
            raise ValueError("Different mobile collections")
        for mode in (
            "before",
            "small",
            "openings",
            "raw",
            "fixed",
            "expanded",
            "empty",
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
