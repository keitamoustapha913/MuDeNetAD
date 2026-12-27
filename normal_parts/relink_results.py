"""Audit span repairs and learned step boundaries from per-photo counts."""

import json
import lzma
import math
import sys
from pathlib import Path

from .blend_results import current as previous
from .flank_results import read, validate
from .recount_results import report

ARCHIVE = Path("normal_parts_relink.xz")


def replay(rows, data, control, mode="full"):
    if rows.keys() != data.keys() or rows.keys() != control.keys():
        raise ValueError("Different collection coverage")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if (r is None) != (control[n] is None):
            raise ValueError("Different paired support discovery")
        if r is None:
            continue
        if not math.isfinite(r["report"]) or r["report"] < 0:
            raise ValueError("Invalid normal calibration")
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different photo coverage")
        for k, (truth, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if set(opts) not in (set(), {"attachment"}, {"learned", "center"}):
                raise ValueError("Inconsistent span proposals")
            for pair in opts.values():
                validate([truth, *pair], truth)
            if old[2]:
                continue
            key = mode
            if mode == "full":
                key = "attachment" if "attachment" in opts else "learned"
            if key in opts:
                out[n][k] = [truth, *opts[key]]
    return out


def current(seed):
    return replay(
        previous(seed), read(ARCHIVE)[seed], read(Path("normal_parts_bridge.xz"))[seed]
    )


if __name__ == "__main__":
    records = {} if len(sys.argv) > 1 else read(ARCHIVE)
    for seed in ("42", "7"):
        rows = previous(seed)
        control = read(Path("normal_parts_bridge.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in rows}
        for mode in ("attachment", "center", "learned", "full"):
            report(seed, rows, replay(rows, records[seed], control, mode), mode)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
