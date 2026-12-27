"""Audit fragment reconstructions across the five saved collections."""

import json
import lzma
import sys
from pathlib import Path

from .slot_profile_results import baseline, describe, extend, pooled, read, validate


def previous(seed):
    rows, eligible = baseline(seed)
    return extend(
        rows, read(Path("normal_parts_slot_profile.xz"))[seed], eligible
    ), eligible


def replay(rows, data, eligible, mode="neural"):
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
            if not opts:
                continue
            if rows[n][k][1:] != opts["before"]:
                raise ValueError("Prior body reconstruction changed")
            if opts[mode][1]:
                out[n][k] = [truth, *opts[mode]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_slot_boundary.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows, eligible = previous(seed)
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        for mode in ("before", "limit", "mean", "neural"):
            out = replay(rows, records[seed], eligible, mode)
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
