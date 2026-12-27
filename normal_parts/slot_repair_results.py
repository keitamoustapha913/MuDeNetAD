"""Replay visible extensions after the same neural insertion decision."""

import json
import lzma
import sys
from pathlib import Path

from .slot_pair_results import describe, pooled, previous, read, replay, validate
from .slot_repair import accept


def compare(rows, prior, data, mode="visible"):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        for k, (truth, score, strength, size, opts) in r["images"].items():
            validate(rows[n][k], truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            # Candidates were generated with prior area zero. Restore the
            # original insertion veto before extending the selected mask.
            if not opts or size <= 0.6 * prior[n][k][2]:
                continue
            if size != rows[n][k][2]:
                raise ValueError("Different insertion area")
            if mode != "before" and accept(
                score, strength, r["floor"], r["weak"], mode
            ):
                out[n][k] = [truth, *opts[mode]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_slot_repair.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        prior = previous(seed)
        eligible = {
            n: r
            for n, r in read(Path("normal_parts_slot_surface.xz"))[seed].items()
            if r is not None
        }
        rows = replay(prior, read(Path("normal_parts_slot_pair.xz"))[seed], eligible)
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible.keys():
            raise ValueError("Different recurring collections")
        for mode in ("before", "straight", "visible"):
            out = compare(rows, prior, records[seed], mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in eligible},
            )
            print(
                [
                    (k, rows[n][k], v)
                    for n in eligible
                    for k, v in out[n].items()
                    if v != rows[n][k]
                ]
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
