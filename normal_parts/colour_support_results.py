"""Audit shared normal-colour detectors against prior pixel counts."""

import json
import lzma
import sys
from pathlib import Path

from .colour_support import choose
from .remnant_results import apply, describe, pooled, previous, read, replay, validate


def baseline(seed):
    rows = apply(
        previous(seed), read(Path("normal_parts_dispersion.xz"))[seed], seed, "balanced"
    )
    records = read(Path("normal_parts_remnant.xz"))[seed]
    matches = [n for n, r in rows.items() if r.keys() == records[1].keys()]
    if len(matches) != 1:
        raise ValueError("Ambiguous remnant coverage")
    name = matches[0]
    rows[name] = replay(rows[name], records, "both")
    return rows


def compare(rows, data, seed, mode):
    if rows.keys() != data.keys():
        raise ValueError("Collection mismatch")
    out = {n: r.copy() for n, r in rows.items()}
    for n, (limits, images) in data.items():
        if images.keys() != rows[n].keys():
            raise ValueError("Different image set")
        for k, (truth, opts) in images.items():
            validate(rows[n][k], truth)
            key = choose(
                limits, {m: v[0][1] for m, v in opts.items()}, rows[n][k][2], seed, mode
            )
            if key:
                m, i = key
                out[n][k] = [truth, *opts[m][i]]
                validate(out[n][k], truth)
    return out


if __name__ == "__main__":
    path = Path("normal_parts_colour_support.xz")
    for seed in ("42", "7"):
        rows = baseline(seed)
        data = (
            {n: read(Path(sys.argv[1]) / f"{n}.xz") for n in rows}
            if len(sys.argv) > 1
            else read(path)
        )
        for mode in ("before", "color", "network", "joint", "gap", "full"):
            out = compare(rows, data, seed, mode)
            print(seed, mode, describe(pooled(out)))
            if mode in ("before", "full"):
                for n, r in out.items():
                    print(n, describe(r))
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f)
