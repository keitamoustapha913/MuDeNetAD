"""Replay end occupancy and endpoint displacement separately and together."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .coupling import MODES, select
from .flank_results import read, validate
from .inlay_results import current as previous
from .inlay_results import eligible
from .recount_results import report

ARCHIVE = Path("normal_parts_coupling.xz")


def replay(rows, data, expected, mode="joint"):
    if data.keys() != expected:
        raise ValueError("Different paired support collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different photo coverage")
        limits = r["limits"]
        if len(limits) != 2 or not np.isfinite(limits).all() or min(limits) < 0:
            raise ValueError("Invalid normal calibration")
        for k, (truth, values, counts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if len(values) > 2 or len(counts) != (1 << len(values)) - 1:
                raise ValueError("Missing mask unions")
            for pair in counts:
                if len(pair) != 2:
                    raise ValueError("Invalid counts")
                validate([truth, *pair], truth)
            bits = 0
            for j, v in enumerate(values):
                if len(v) != 3 or not np.isfinite(v).all() or min(v[:2]) < 0:
                    raise ValueError("Invalid endpoint evidence")
                if select(v, limits, mode):
                    bits |= 1 << j
            if bits and not old[2]:
                out[n][k] = [truth, *counts[bits - 1]]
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
                n: read(Path(sys.argv[1]) / f"{n}{seed}_occupancy.xz") for n in products
            }
        for mode in MODES:
            report(seed, rows, replay(rows, records[seed], products, mode), mode)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
