"""Audit agreement, novelty and combined predictions against previous counts."""

import json
import lzma
import sys
from pathlib import Path

from .motif_space_results import describe, pooled, previous, read, replay, validate


def baseline(seed):
    control = read(Path("normal_parts_object_partition.xz"))[seed]
    data = read(Path("normal_parts_motif_space.xz"))[seed]
    return replay(previous(seed), control, data, "matched")


def apply(rows, records, mode):
    if rows.keys() != records.keys():
        raise ValueError("Different collection coverage")
    out = {n: r.copy() for n, r in rows.items()}
    for n, r in records.items():
        if r is None:
            continue
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different image coverage")
        for k, (truth, opts) in r["images"].items():
            validate(rows[n][k], truth)
            for key in mode.split("+"):
                if key in opts:
                    out[n][k] = [truth, *opts[key]]
                    validate(out[n][k], truth)
                    break
    return out


if __name__ == "__main__":
    path = Path("normal_parts_mode_islands.xz")
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        if len(sys.argv) > 1:
            data[seed] = {
                name: read(Path(sys.argv[1]) / f"{name}{seed}.xz") for name in rows
            }
        for mode in (
            "before",
            "conflict",
            "known",
            "drift",
            "known+drift",
            "conflict+drift",
            "pair",
            "empty",
            "pair+empty",
        ):
            new = rows if mode == "before" else apply(rows, data[seed], mode)
            print(seed, mode, describe(pooled(new)), describe(new["juice_bottle"]))
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
