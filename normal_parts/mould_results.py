"""Audit shared patch classification against both single-signal controls."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .flank_results import read, validate
from .mould import select
from .recount_results import report
from .rupture_results import current as previous

ARCHIVE = Path("normal_parts_mould.xz")
MODES = ("contrast", "neural", "both")


def replay(rows, data, mode="both", margin=0.25):
    if rows.keys() != data.keys():
        raise ValueError("Different collection coverage")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        cut = np.asarray(r["cut"])
        if cut.shape != (2,) or not np.isfinite(cut).all() or cut.min() < 0:
            raise ValueError("Invalid normal calibration")
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different photos")
        for k, (truth, values, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            values = np.asarray(values)
            if values.size and (
                values.shape != (len(values), 2) or not np.isfinite(values).all()
            ):
                raise ValueError("Invalid scores")
            if opts.keys() != {m for m in MODES if select(values, cut, m) is not None}:
                raise ValueError("Missing or unexpected candidate")
            for pair in opts.values():
                validate([truth, *pair], truth)
            if not old[2] and select(values, cut, mode, margin) is not None:
                out[n][k] = [truth, *opts[mode]]
    return out


def current(seed):
    return replay(previous(seed), read(ARCHIVE)[seed])


if __name__ == "__main__":
    records = {} if len(sys.argv) > 1 else read(ARCHIVE)
    for seed in ("42", "7"):
        rows = previous(seed)
        if len(sys.argv) > 1:
            records[seed] = {n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in rows}
        for mode in MODES:
            for margin in (0, 0.25, 0.5):
                report(
                    seed,
                    rows,
                    replay(rows, records[seed], mode, margin),
                    f"{mode}_{margin}",
                )
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
