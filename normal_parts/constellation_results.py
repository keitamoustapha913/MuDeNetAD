"""Replay learned slots in place of global quantity alarms."""

import json
import lzma
import sys
from pathlib import Path

from .learned_spread_results import apply, describe, pooled, previous, read
from .verified_pair_results import validate


def prior(seed):
    return apply(
        previous(seed), read(Path("normal_parts_learned_spread.xz"))[seed], "selective"
    )


def replace(rows, records, details, mode):
    if rows.keys() != records.keys():
        raise ValueError("Different collection coverage")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in records.items():
        if r is None:
            continue
        images = r["images"]
        detail = details[n]["images"]
        if images.keys() != rows[n].keys() or detail.keys() != images.keys():
            raise ValueError("Different image coverage")
        for k, (truth, opts) in images.items():
            validate(rows[n][k], truth)
            if detail[k][0] != truth:
                raise ValueError("Different detail truth")
            a = opts[mode]
            if not a[1]:
                a = detail[k][1].get("absent_expanded", [0, 0])
            out[n][k] = [truth, *a]
            validate(out[n][k], truth)
    return out


if __name__ == "__main__":
    path = Path("normal_parts_constellation.xz")
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = prior(seed)
        details = read(Path("normal_parts_detail_displacement.xz"))[seed]
        if len(sys.argv) > 1:
            data[seed] = {
                name: read(Path(sys.argv[1]) / f"{name}{seed}.xz") for name in rows
            }
        for mode in ("before", "slots", "joint", "mass", "slots_all", "mass_all"):
            new = rows if mode == "before" else replace(rows, data[seed], details, mode)
            print(seed, mode, describe(pooled(new)), describe(new["pushpins"]))
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
