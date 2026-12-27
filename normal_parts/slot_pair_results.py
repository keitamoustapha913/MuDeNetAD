"""Audit duplicate and foreign object predictions across five collections."""

import json
import lzma
import sys
from pathlib import Path

from .material_profile_results import (
    baseline,
    compare,
    describe,
    pooled,
    read,
    validate,
)
from .slot_pair import choose, limits_from


def previous(seed):
    return compare(
        baseline(seed),
        read(Path("normal_parts_material_profile.xz"))[seed],
        read(Path("normal_parts_track_residual.xz"))[seed],
    )


def replay(rows, data, eligible, mode="full"):
    out = {n: d.copy() for n, d in rows.items()}
    if data.keys() != eligible.keys():
        raise ValueError("Different recurring collections")
    for n, (pairs, inserts) in data.items():
        if (
            rows[n].keys() != pairs["images"].keys()
            or rows[n].keys() != inserts["images"].keys()
        ):
            raise ValueError("Image mismatch")
        limits = limits_from(inserts["cal"])
        for k, (truth, scores, opts) in pairs["images"].items():
            validate(rows[n][k], truth)
            ref, low, _, masks = inserts["images"][k]
            if truth != ref:
                raise ValueError("Different reference area")
            for pair in [*opts.values(), *masks.values()]:
                validate([truth, *pair], truth)
            key = choose(
                scores,
                {a: v[1] for a, v in opts.items()},
                pairs["floor"],
                low,
                eligible[n]["mass"],
                {a: v[1] for a, v in masks.items()},
                limits,
                rows[n][k][2],
                mode,
            )
            if key is not None:
                out[n][k] = [truth, *(opts | masks)[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_slot_pair.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        eligible = {
            n: r
            for n, r in read(Path("normal_parts_slot_surface.xz"))[seed].items()
            if r is not None
        }
        if len(sys.argv) > 1:
            records[seed] = {
                n: [read(Path(folder) / f"{n}{seed}.xz") for folder in sys.argv[1:3]]
                for n in eligible
            }
        for mode in (
            "before",
            "bodies",
            "project",
            "neural",
            "visible",
            "unfiltered",
            "bright",
            "base",
            "insert",
            "full",
        ):
            out = replay(rows, records[seed], eligible, mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in eligible},
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
