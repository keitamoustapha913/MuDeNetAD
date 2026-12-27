"""Audit foreground recovery over all five collections."""

import json
import lzma
import sys
from pathlib import Path

from .motif_damage_results import describe, pooled, previous, read, replay, validate
from .stable_outline import choose, eligible


def baseline(seed):
    return replay(
        previous(seed), read(Path("normal_parts_motif_damage.xz"))[seed], "full"
    )


def compare(rows, data, mode):
    if rows.keys() != data.keys():
        raise ValueError("Different collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, record in data.items():
        r = record["report"]
        if eligible(*record["stability"]) != (r is not None):
            raise ValueError("Inconsistent outline discovery")
        if r is None:
            continue
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Image mismatch")
        for k, (truth, opts) in r["images"].items():
            validate(rows[n][k], truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose({name: v[1] for name, v in opts.items()}, rows[n][k][2], mode)
            if key:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_stable_outline.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        if len(sys.argv) > 1:
            records[seed] = {n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in rows}
        for mode in ("before", "fixed", "global", "local", "wide", "rough", "replace"):
            out = compare(rows, records[seed], mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n, r in records[seed].items() if r["report"]},
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
