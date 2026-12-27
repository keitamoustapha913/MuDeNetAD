"""Audit predicted shapes and aligned strip anomalies against prior counts."""

import json
import lzma
import sys
from pathlib import Path

from .bridge_surface import choose
from .slot_surface_results import describe, pooled, previous, read, replay, validate


def baseline(seed):
    return replay(
        previous(seed), read(Path("normal_parts_slot_surface.xz"))[seed], "replace"
    )


def compare(rows, data, control, mode):
    if rows.keys() != data.keys() or rows.keys() != control.keys():
        raise ValueError("Different collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if (r is None) != (control[n] is None):
            raise ValueError("Different bridge discovery")
        if r is None:
            continue
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Image mismatch")
        for k, (truth, confidence, opts) in r["images"].items():
            validate(rows[n][k], truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose(opts, confidence, rows[n][k][2] / r["area"], mode)
            if key:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_bridge_surface.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        control = read(Path("normal_parts_bridge.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in rows}
        for mode in (
            "before",
            "loose",
            "pale",
            "terminal",
            "split",
            "strip",
            "wide",
            "local",
            "full",
        ):
            out = compare(rows, records[seed], control, mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n, r in records[seed].items() if r},
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
