"""Replay end predictions only where earlier stages made no prediction."""

import json
import lzma
import sys
from pathlib import Path

from .slot_repair_results import (
    compare,
    describe,
    pooled,
    previous,
    read,
    replay,
    validate,
)


def baseline(seed):
    prior = previous(seed)
    eligible = {
        n: r
        for n, r in read(Path("normal_parts_slot_surface.xz"))[seed].items()
        if r is not None
    }
    rows = replay(prior, read(Path("normal_parts_slot_pair.xz"))[seed], eligible)
    return compare(
        rows, prior, read(Path("normal_parts_slot_repair.xz"))[seed]
    ), eligible


def extend(rows, data, eligible, mode="neural"):
    if data.keys() != eligible.keys():
        raise ValueError("Different recurring collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if r is None or rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        for k, (truth, opts) in r["images"].items():
            validate(rows[n][k], truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            if not rows[n][k][2] and mode in opts:
                out[n][k] = [truth, *opts[mode]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_slot_profile.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows, eligible = baseline(seed)
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        for mode in ("before", "fixed", "neural"):
            out = extend(rows, records[seed], eligible, mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in eligible},
            )
            print(
                [(k, v) for n in eligible for k, v in out[n].items() if v != rows[n][k]]
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
