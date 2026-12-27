"""Audit each paired-component warning and their joint effect."""

import json
import lzma
import sys
from pathlib import Path

from .mode_tracks_results import describe, pooled, previous, read, replay, validate


def baseline(seed):
    control = read(Path("normal_parts_mode_islands.xz"))[seed]
    data = read(Path("normal_parts_mode_tracks.xz"))[seed]
    return replay(previous(seed), control, data, "clear")


def apply(rows, records, mode):
    if rows.keys() != records.keys():
        raise ValueError("Different collection coverage")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in records.items():
        if r is None:
            continue
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different photo coverage")
        for k, (truth, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if len(opts) > 1:
                raise ValueError("Conflicting actions")
            for key, counts in opts.items():
                if mode in ("all", key):
                    out[n][k] = [truth, *counts]
                    validate(out[n][k], truth)
    return out


if __name__ == "__main__":
    path = Path("normal_parts_bridge.xz")
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        if len(sys.argv) > 1:
            data[seed] = {
                name: read(Path(sys.argv[1]) / f"{name}{seed}.xz") for name in rows
            }
        for mode in ("before", "missing", "end", "multiple", "position", "type", "all"):
            new = rows if mode == "before" else apply(rows, data[seed], mode)
            print(
                seed, mode, describe(pooled(new)), describe(new["splicing_connectors"])
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
