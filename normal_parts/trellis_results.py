"""Audit separator predictions over the complete five-product benchmark."""

import json
import lzma
import sys
from pathlib import Path

from .flank_results import read, validate
from .neighbour_results import current as previous
from .recount_results import report


def replay(rows, data, mode="full"):
    if rows.keys() != data.keys():
        raise ValueError("Different collection coverage")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if r is None:
            continue
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different photo coverage")
        if not 0 < r["positions"] or any(
            not 0 <= v <= r["strips"] for v in r["active"].values()
        ):
            raise ValueError("Invalid separator counts")
        for k, (truth, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = "full" if mode == "empty" else mode
            if key in opts and (mode != "empty" or not old[2]):
                out[n][k] = [truth, *opts[key]]
    return out


def current(seed):
    return replay(previous(seed), read(Path("normal_parts_trellis.xz"))[seed])


if __name__ == "__main__":
    path = Path("normal_parts_trellis.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        if len(sys.argv) > 1:
            records[seed] = {n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in rows}
        for mode in ("fixed", "translation", "contrast", "empty", "full"):
            report(seed, rows, replay(rows, records[seed], mode), mode)
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
