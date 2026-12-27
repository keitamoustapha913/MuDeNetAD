"""Audit shared surface networks at fixed training and different inspection coverage."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .five_product_audit import audit
from .flank_results import read, validate
from .habitat_trim import current as previous
from .multisurface import select

ARCHIVE = Path("normal_parts_multisurface.xz")


def replay(rows, data, count=4, factor=0.9, *, alone=False):
    if data.keys() != rows.keys():
        raise ValueError("Different collections")
    if not 1 <= count <= 4:
        raise ValueError("Invalid group count")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        cut = np.asarray(r["limits"])
        if cut.shape != (4, 3) or not np.isfinite(cut).all() or cut.min() < 0:
            raise ValueError("Invalid normal calibration")
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different photos")
        for k, (truth, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if len(opts) != 4:
                raise ValueError("Missing surface comparison")
            for (v, counts), limit in zip(opts, cut, strict=True):
                if len(v) != 3 or not np.isfinite(v).all() or min(v) < 0:
                    raise ValueError("Invalid score")
                if (v[2] > limit[2]) != (counts is not None):
                    raise ValueError("Missing or unexpected proposal")
                if counts is not None:
                    if len(counts) != 2:
                        raise ValueError("Invalid counts")
                    validate([truth, *counts], truth)
            if alone or not old[2]:
                idx = select([v for v, _ in opts[:count]], cut[:count], factor)
                out[n][k] = [truth, 0, 0] if idx is None else [truth, *opts[idx][1]]
    return out


if __name__ == "__main__":
    records = {} if len(sys.argv) > 1 else read(ARCHIVE)
    for seed in ("42", "7"):
        base = previous(seed)
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}_multi.xz") for n in base
            }
        for count in (1, 2, 4):
            for factor in (0.9, 1, 1.25, 1.5, 2):
                for alone in (True, False):
                    out = replay(base, records[seed], count, factor, alone=alone)
                    changed = [
                        (n, k, v)
                        for n, d in out.items()
                        for k, v in d.items()
                        if v != base[n][k]
                    ]
                    for n, g, (score, mean, miss, alarms, ok) in audit(out):
                        if n == "all" and g == "structural_anomalies":
                            print(
                                seed,
                                count,
                                factor,
                                "alone" if alone else "extend",
                                round(score, 3),
                                round(mean, 3),
                                miss,
                                alarms,
                                len(changed),
                                [v for v in changed if v[-1][1]] if not alone else "",
                            )
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
