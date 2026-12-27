"""Audit material separation, surface novelty and spill detection."""

import json
import lzma
import sys
from pathlib import Path

from .dispersion import choose
from .track_residual import SELECTED
from .track_residual_results import baseline, describe, pooled, read, replay, validate


def previous(seed):
    return replay(
        baseline(seed),
        read(Path("normal_parts_track_residual.xz"))[seed],
        seed,
        SELECTED,
    )


def apply(rows, data, seed, mode):
    control = read(Path("normal_parts_repeatable.xz"))[seed]
    if set(data) != {n for n, r in control.items() if r is not None}:
        raise ValueError("Different material coverage")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys() or r["areas"] != control[n]["areas"]:
            raise ValueError("Different images or subdivisions")
        for k, (truth, peaks, opts) in r["images"].items():
            validate(rows[n][k], truth)
            key = choose(r, rows[n][k][2], peaks, opts, mode)
            if key in opts:
                out[n][k] = [truth, *opts[key]]
                validate(out[n][k], truth)
    return out


if __name__ == "__main__":
    path = Path("normal_parts_dispersion.xz")
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        if len(sys.argv) > 1:
            data[seed] = read(Path(sys.argv[1]) / f"{seed}.xz")
        for mode in (
            "before",
            "split",
            "local",
            "both",
            "native",
            "full",
            "extra",
            "strong",
            "balanced",
        ):
            new = apply(rows, data[seed], seed, mode)
            print(seed, mode, describe(pooled(new)), describe(new["breakfast_box"]))
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
