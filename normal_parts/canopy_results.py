"""Audit top-five reach separately from normal-calibrated alarms."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .annulus_results import current as before
from .canopy import allocate, calibrate, select
from .five_product_audit import COUNTS, audit
from .flank_results import read, validate
from .sieve_results import ARCHIVE as FOCUSED
from .sieve_results import ceiling

ARCHIVE = Path("normal_parts_canopy.xz")
MODES = ("plain", "spatial")


def verify(rows, data):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    for n, r in data.items():
        calibrate(r["cal"])
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different photos")
        for k, (truth, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if len(opts) > 5:
                raise ValueError("Too many proposals")
            for x, h, p in opts:
                validate([truth, h, p], truth)
                if len(x) != 5 or not np.isfinite(x).all() or min(x) < 0:
                    raise ValueError("Invalid region")


def replay(rows, data, mode="spread", margin=1.4):
    verify(rows, data)
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        cut = calibrate(r["cal"])
        for k, (truth, opts) in r["images"].items():
            if rows[n][k][2]:
                continue
            j = select([x for x, _, _ in opts], cut, mode, margin)
            if j is not None:
                out[n][k] = [truth, *opts[j][1:]]
    return out


def report(rows, data):
    verify(rows, data)
    for count in (1, 5):
        cases = {n: {"test": r["images"]} for n, r in data.items()}
        scores = list(ceiling(rows, cases, count))
        print(count, scores, np.sum([s[1:] for s in scores], axis=0))
    for mode in ("spread", "mass", "peak", "average", "confirmed"):
        for margin in (1.0, 1.4):
            out = replay(rows, data, mode, margin)
            changed = [
                (n[:3], k[-3:], round(200 * h / (t + p), 1))
                for n, d in out.items()
                for k, (t, h, p) in d.items()
                if not rows[n][k][2] and p and t
            ]
            all_scores = next(
                v
                for n, g, v in audit(out)
                if n == "all" and g == "structural_anomalies"
            )
            print(mode, margin, all_scores, changed, flush=True)


def budgets(rows, focused, wide):
    verify(rows, wide)
    if focused.keys() != wide.keys():
        raise ValueError("Different products")
    for local_count in range(6):
        combined = {}
        for n, r in wide.items():
            local = focused[n]["test"]
            if local.keys() != r["images"].keys():
                raise ValueError("Different images")
            cases = {}
            for k, (truth, opts) in r["images"].items():
                t, a = local[k]
                if truth != t:
                    raise ValueError("Different masks")
                cases[k] = [t, allocate(a, opts, local_count)]
            combined[n] = {"test": cases}
        scores = list(ceiling(rows, combined))
        yield local_count, np.sum([s[1:] for s in scores], axis=0)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        archive = {
            s: {m: {n: read(folder / f"{n}{s}_{m}.xz") for n in COUNTS} for m in MODES}
            for s in ("42", "7")
        }
    else:
        archive = read(ARCHIVE)
    for seed, record in archive.items():
        rows = before(seed)
        focused = read(FOCUSED)[seed]
        for mode, d in record.items():
            print(seed, mode)
            report(rows, d)
            for count, totals in budgets(rows, focused, d):
                print("budget", seed, mode, count, totals)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(archive, f, allow_nan=False)
