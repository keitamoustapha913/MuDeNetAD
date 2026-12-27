"""Audit material deficits against every previously evaluated photograph."""

import json
import lzma
import sys
from pathlib import Path

from .flank_results import read, validate
from .recount_results import report
from .trellis_results import current as previous

ARCHIVE = Path("normal_parts_blend.xz")


def eligible(seed):
    reference = read(Path("normal_parts_repeatable.xz"))[seed]
    return {k for k, v in reference.items() if v is not None}


def replay(rows, data, expected, mode="full"):
    if data.keys() != expected:
        raise ValueError("Different material collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, images in data.items():
        if images.keys() != rows[n].keys():
            raise ValueError("Different photo coverage")
        for k, (truth, opts) in images.items():
            old = rows[n][k]
            validate(old, truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            if not old[2] and mode in opts:
                out[n][k] = [truth, *opts[mode]]
    return out


def current(seed):
    return replay(previous(seed), read(ARCHIVE)[seed], eligible(seed))


if __name__ == "__main__":
    records = {} if len(sys.argv) > 1 else read(ARCHIVE)
    for seed in ("42", "7"):
        rows = previous(seed)
        products = eligible(seed)
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in products
            }
        for mode in ("amount", "clusters", "full"):
            report(seed, rows, replay(rows, records[seed], products, mode), mode)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
