"""Measure the benefit of learning orientation from normal object appearances."""

import json
import lzma
import sys
from pathlib import Path

from .colour_support_results import baseline, compare, describe, pooled, read, validate
from .slot_surface import choose


def previous(seed):
    return compare(
        baseline(seed), read(Path("normal_parts_colour_support.xz")), seed, "full"
    )


def replay(rows, data, mode):
    if rows.keys() != data.keys():
        raise ValueError("Different collection coverage")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if r is None:
            continue
        if r["images"].keys() != rows[n].keys():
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
    path = Path("normal_parts_slot_surface.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        if len(sys.argv) > 1:
            records[seed] = {n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in rows}
        for mode in ("before", "body", "straight", "neural", "replace"):
            out = replay(rows, records[seed], mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n, r in records[seed].items() if r},
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
