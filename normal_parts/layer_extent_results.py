"""Replay material boundary and visible surface controls over all five collections."""

import json
import lzma
import sys
from pathlib import Path

from .bridge_results import apply, baseline, describe, pooled, read, validate


def select(keys, masks, tracked, variant):
    if "clear" in tracked:
        return None
    if "change" in keys and "change" in masks:
        return masks["change"]
    if "surface" in keys and ("conflict" in variant or "drift" in variant):
        return masks["surface"]
    return None


def replay(rows, records, seed, keys):
    islands = read(Path("normal_parts_mode_islands.xz"))[seed]
    tracks = read(Path("normal_parts_mode_tracks.xz"))[seed]
    if records.keys() != tracks.keys():
        raise ValueError("Collection mismatch")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in records.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Image mismatch")
        for k, (truth, opts) in r["images"].items():
            validate(rows[n][k], truth)
            chosen = select(
                keys, opts, tracks[n]["images"][k][1], islands[n]["images"][k][1]
            )
            if chosen is not None:
                out[n][k] = [truth, *chosen]
                validate(out[n][k], truth)
    return out


if __name__ == "__main__":
    path = Path("normal_parts_layer_extent.xz")
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = apply(baseline(seed), read(Path("normal_parts_bridge.xz"))[seed], "all")
        if len(sys.argv) > 1:
            data[seed] = read(Path(sys.argv[1]) / f"{seed}.xz")
        for keys in ("before", "surface", "change", "surface+change"):
            new = replay(rows, data[seed], seed, keys)
            print(seed, keys, describe(pooled(new)), describe(new["juice_bottle"]))
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
