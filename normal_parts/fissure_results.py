"""Replace only the outline of each accepted shared patch proposal."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .flank_results import read, validate
from .mould import select
from .mould_results import ARCHIVE as PATCHES
from .mould_results import previous
from .mould_results import replay as brightness
from .recount_results import report

ARCHIVE = Path("normal_parts_fissure.xz")
VARIANTS = ("weighted", "overlap", "equal", "mixed")


def replay(rows, patches, records, calibrated=False):
    if rows.keys() != records.keys() or rows.keys() != patches.keys():
        raise ValueError("Different product coverage")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in records.items():
        p = patches[n]
        if p["images"].keys() != rows[n].keys():
            raise ValueError("Different patch coverage")
        curve = np.asarray(r["curve"])
        if curve.shape != (19,) or not np.all((curve >= 0) & (curve <= 1)):
            raise ValueError("Invalid validation curve")
        expected = {
            k
            for k, (_, values, _) in p["images"].items()
            if select(np.asarray(values), np.asarray(p["cut"]), margin=0.25) is not None
        }
        if r["images"].keys() != expected:
            raise ValueError("Different accepted patches")
        for k, (truth, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if len(opts) != 2:
                raise ValueError("Missing threshold comparison")
            for pair in opts:
                validate([truth, *pair], truth)
            if not old[2]:
                out[n][k] = [truth, *opts[int(calibrated)]]
    return out


def current(seed):
    return replay(previous(seed), read(PATCHES)[seed], read(ARCHIVE)[seed]["mixed"])


if __name__ == "__main__":
    data = {} if len(sys.argv) > 1 else read(ARCHIVE)
    for seed in ("42", "7"):
        rows = previous(seed)
        patches = read(PATCHES)[seed]
        baseline = brightness(rows, patches)
        if len(sys.argv) > 1:
            data[seed] = {
                name: read(Path(sys.argv[1]) / f"{seed}_{name}.xz") for name in VARIANTS
            }
        for name in VARIANTS:
            for calibrated in (False, True):
                out = replay(rows, patches, data[seed][name], calibrated)
                report(seed, baseline, out, name + ("_cal" if calibrated else ""))
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(data, f, allow_nan=False)
