"""Recount real alarms on empty predictions for matched normal training runs."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .annulus import calibration, decision, spread
from .contour_transfer_results import current as before
from .five_product_audit import COUNTS, audit
from .flank_results import read, validate

ARCHIVE = Path("normal_parts_annulus.xz")
MODES = ("100", "101", "200", "201")


def replay(rows, data, margin=1.0, confirmation=0.9):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        cut = calibration(r["cal"])
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different images")
        for k, (truth, v, counts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if len(v) != 3 or not np.isfinite(v).all() or min(v) < 0:
                raise ValueError("Invalid scores")
            if len(counts) != (3 if v[2] > cut[2] else 0):
                raise ValueError("Different eligibility")
            for pair in counts:
                if len(pair) != 2:
                    raise ValueError("Bad mask")
                validate([truth, *pair], truth)
            if (
                not old[2]
                and counts
                and (
                    spread(v, cut, margin)
                    if confirmation is None
                    else decision(v, cut, margin, confirmation)
                )
            ):
                out[n][k] = [truth, *counts[2]]
    return out


def current(seed):
    return replay(before(seed), read(ARCHIVE)[seed]["200"], 1.4, None)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        archive = {
            s: {m: {n: read(folder / f"{n}{s}_{m}.xz") for n in COUNTS} for m in MODES}
            for s in ("42", "7")
        }
    else:
        archive = read(ARCHIVE)
    for s, record in archive.items():
        rows = before(s)
        for m, d in record.items():
            for margin, confirmation in [
                (1, 0),
                (1, 0.9),
                *((m, None) for m in (1, 1.25, 1.35, 1.4, 1.45, 1.5)),
            ]:
                out = replay(rows, d, margin, confirmation)
                changed = [
                    (n[:3], k[0] + k[-3:], round(200 * h / (t + p), 1))
                    for n, r in out.items()
                    for k, (t, h, p) in r.items()
                    if not rows[n][k][2] and p
                ]
                scores = [
                    (round(v[1], 3), v[2], v[3])
                    for n, g, v in audit(out)
                    if n in ("breakfast_box", "all") and g == "structural_anomalies"
                ]
                print(s, m, margin, confirmation, scores, changed)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(archive, f, allow_nan=False)
