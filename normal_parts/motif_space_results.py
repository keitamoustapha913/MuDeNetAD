"""Audit broad mask replacement and residual length predictions."""

import json
import lzma
import sys
from pathlib import Path

from .constellation_results import describe, pooled, prior, read, replace, validate


def previous(seed):
    return replace(
        prior(seed),
        read(Path("normal_parts_constellation.xz"))[seed],
        read(Path("normal_parts_detail_displacement.xz"))[seed],
        "joint",
    )


def replay(rows, control, records, mode):
    if set(records) != {name for name, r in control.items() if r is not None}:
        raise ValueError("Different motif collections")
    result = {name: r.copy() for name, r in rows.items()}
    for n, r in records.items():
        images = r["images"]
        if images.keys() != {k for k, v in rows[n].items() if v[2] > r["area"] / 2}:
            raise ValueError("Different candidate coverage")
        for k, (truth, opts) in images.items():
            validate(rows[n][k], truth)
            signals = control[n]["images"][k][1]
            protected = "short" in signals or "layout_confident" in signals
            key = "area" if mode == "area" else "free"
            if not protected and mode in opts:
                key = mode
            result[n][k] = [truth, *opts[key]]
            validate(result[n][k], truth)
    return result


if __name__ == "__main__":
    path = Path("normal_parts_motif_space.xz")
    control = read(Path("normal_parts_object_partition.xz"))
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        if len(sys.argv) > 1:
            data[seed] = read(Path(sys.argv[1]) / f"{seed}.xz")
        for mode in ("before", "area", "free", "size", "learned", "matched"):
            new = (
                rows
                if mode == "before"
                else replay(rows, control[seed], data[seed], mode)
            )
            print(seed, mode, describe(pooled(new)), describe(new["screw_bag"]))
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
