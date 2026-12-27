"""Audit conditional synthetic training over archived candidate counts."""

import json
import lzma
import sys
from pathlib import Path

from .mobile_agreement_results import (
    baseline,
    compare,
    describe,
    pooled,
    read,
    validate,
)
from .mobile_copy import choose, limits_from


def previous(seed):
    return compare(
        baseline(seed),
        read(Path("normal_parts_mobile_agreement.xz"))[seed],
        read(Path("normal_parts_colour_support.xz")),
        seed,
    )


def replay(rows, data, mode="full"):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Image mismatch")
        limits = limits_from(r["cal"])
        for k, (truth, agreement, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if opts.keys() != limits[1].keys():
                raise ValueError("Missing calibrated response")
            scores = {}
            for name, (score, *pairs) in opts.items():
                if len(pairs) != 3 or score < 0 or bool(score) != bool(pairs[0][1]):
                    raise ValueError("Invalid candidate sizes")
                for pair in pairs:
                    validate([truth, *pair], truth)
                scores[name] = score
            selected = choose(scores, limits, agreement, rows[n][k][2], mode)
            if selected is not None:
                key, i = selected
                out[n][k] = [truth, *opts[key][i + 1]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_mobile_copy.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        eligible = read(Path("normal_parts_mobile_agreement.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible.keys():
            raise ValueError("Different mobile collections")
        for mode in ("before", "broad", "raw", "weak", "hull", "strong", "full"):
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
