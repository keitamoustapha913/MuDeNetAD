"""Audit broad material outlines against earlier predictions."""

import json
import lzma
import sys
from pathlib import Path

from .band_intrusion_results import baseline, compare, describe, pooled, read, validate
from .band_outline import choose, limits_from


def previous(seed):
    profiles = read(Path("normal_parts_material_profile.xz"))[seed]
    return compare(
        baseline(seed), read(Path("normal_parts_band_intrusion.xz"))[seed], profiles
    ), profiles


def replay(rows, data, profiles, mode="mid"):
    if data.keys() != profiles.keys():
        raise ValueError("Different material profile collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        limits = limits_from(r["cal"])
        for k, (truth, stats, opts) in r["images"].items():
            validate(rows[n][k], truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose(stats, limits, rows[n][k][2], profiles[n]["area"], mode)
            if key is not None and opts[key][1]:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_band_outline.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows, profiles = previous(seed)
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in profiles
            }
        for mode in ("before", "all", "coarse", "low", "high", "mid"):
            out = replay(rows, records[seed], profiles, mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in profiles},
            )
            if mode == "mid":
                print(
                    [
                        (k, v)
                        for n in profiles
                        for k, v in out[n].items()
                        if v != rows[n][k]
                    ]
                )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
