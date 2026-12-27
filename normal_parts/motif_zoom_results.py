"""Measure the contribution of enlarged learned motifs across both runs."""

import json
import lzma
import sys
from pathlib import Path

from .band_outline_results import describe, pooled, previous, read, replay, validate
from .motif_zoom import choose, limits_from


def baseline(seed):
    rows, profiles = previous(seed)
    return replay(rows, read(Path("normal_parts_band_outline.xz"))[seed], profiles)


def compare(rows, data, mode="full"):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        limits = limits_from(r["cal"])
        for k, (truth, score, scale, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if set(opts) != {"fixed", "wide", "learned", "expanded"}:
                raise ValueError("Missing outline")
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose(score, scale, r["side"], rows[n][k][2], limits, mode)
            if key and opts[key][1]:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_motif_zoom.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        eligible = read(Path("normal_parts_mobile_copy.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible.keys():
            raise ValueError("Different mobile collections")
        for mode in ("before", "fixed", "wide", "learned", "strict", "full"):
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
