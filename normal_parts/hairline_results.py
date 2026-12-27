"""Replay narrow shadow proposals and compare decision and outline controls."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .coupling_results import current as previous
from .five_product_audit import audit
from .flank_results import read, validate
from .hairline import MODES, select

ARCHIVE = Path("normal_parts_hairline.xz")


def replay(rows, data, mode="local", factor=2, pad=2):
    if rows.keys() != data.keys():
        raise ValueError("Different collections")
    if factor < 1:
        raise ValueError("Below archived threshold")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        cut = np.asarray(r["cut"])
        if cut.shape != (4,) or not np.isfinite(cut).all() or min(cut[[0, 1, 3]]) < 0:
            raise ValueError("Invalid normal calibration")
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different photos")
        for k, (truth, values, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            values = np.asarray(values)
            if len(values) and (
                values.shape != (len(values), 4) or not np.isfinite(values).all()
            ):
                raise ValueError("Invalid scores")
            if opts.keys() != {str(j) for j, v in enumerate(values) if (v > cut).any()}:
                raise ValueError("Missing or unexpected candidate")
            for pairs in opts.values():
                if len(pairs) != 3:
                    raise ValueError("Missing outline")
                for pair in pairs:
                    validate([truth, *pair], truth)
            idx = select(values, cut, mode, factor)
            if idx is not None and not old[2]:
                out[n][k] = [truth, *opts[str(idx)][pad]]
    return out


def current(seed):
    return replay(previous(seed), read(ARCHIVE)[seed])


if __name__ == "__main__":
    records = {} if len(sys.argv) > 1 else read(ARCHIVE)
    for seed in ("42", "7"):
        rows = previous(seed)
        if len(sys.argv) > 1:
            records[seed] = {n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in rows}
        for mode, factor, pad in (
            [(m, 2, 2) for m in MODES]
            + [("local", f, 2) for f in (1, 1.5, 2.5)]
            + [("local", 2, p) for p in (0, 1)]
        ):
            out = replay(rows, records[seed], mode, factor, pad)
            changed = [
                (n, k, v)
                for n, d in out.items()
                for k, v in d.items()
                if v != rows[n][k]
            ]
            print(seed, mode, factor, pad, len(changed), changed[:3])
            for n, g, result in audit(out):
                if n in ("breakfast_box", "all") and g == "structural_anomalies":
                    print(n, result)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
