"""Audit the local and wider context tasks with identical calibration and outline controls."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .flank_results import read, validate
from .hairline_results import current as previous
from .recount_results import report
from .rind import limits, select
from .rupture_results import eligible

ARCHIVE = Path("normal_parts_rind.xz")


def replay(rows, data, expected, mode="peak", factor=1.5, pad=1, *, selector=select):
    if data.keys() != expected:
        raise ValueError("Different material coverage")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        cut = limits(r["cal"])
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different photo coverage")
        for k, (truth, values, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if len(values) != 3 or not np.isfinite(values).all() or min(values) < 0:
                raise ValueError("Invalid patch scores")
            if len(opts) != (3 if max(values) > 0 else 0):
                raise ValueError("Missing or unexpected patch")
            for choices in opts:
                if len(choices) != 3:
                    raise ValueError("Missing boundary controls")
                for pair in choices:
                    if len(pair) != 2:
                        raise ValueError("Invalid counts")
                    validate([truth, *pair], truth)
            j = selector(values, cut, mode, factor)
            if j is not None and not old[2]:
                out[n][k] = [truth, *opts[j][pad]]
    return out


def current(seed):
    return replay(previous(seed), read(ARCHIVE)[seed]["16"], eligible(seed))


if __name__ == "__main__":
    records = {} if len(sys.argv) > 1 else read(ARCHIVE)
    for seed in ("42", "7"):
        rows = previous(seed)
        products = eligible(seed)
        if len(sys.argv) > 1:
            records[seed] = {
                c: {n: read(Path(sys.argv[1]) / f"{n}{seed}_{c}.xz") for n in products}
                for c in ("16", "8")
            }
        for c in ("16", "8"):
            for mode, factor, pad in [
                (m, f, 1) for m in ("peak", "average", "mass") for f in (1, 1.5, 2)
            ] + [("peak", 1.5, p) for p in (0, 2)]:
                report(
                    seed,
                    rows,
                    replay(rows, records[seed][c], products, mode, factor, pad),
                    f"{c}_{mode}_{factor}_{pad}",
                )
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
