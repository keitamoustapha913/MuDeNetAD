"""Replay periodic texture candidates against earlier predictions."""

import sys
from pathlib import Path

from .dispersion_results import apply, describe, pooled, previous, read, validate
from .remnant import choose


def replay(rows, data, mode):
    limits, images = data
    if images.keys() != rows.keys():
        raise ValueError("Different image coverage")
    out = rows.copy()
    for k, (truth, opts) in images.items():
        validate(rows[k], truth)
        key = choose(limits, {name: v[1] for name, v in opts.items()}, mode)
        if key:
            out[k] = [truth, *opts[key]]
            validate(out[k], truth)
    return out


if __name__ == "__main__":
    for seed in ("42", "7"):
        rows = apply(
            previous(seed),
            read(Path("normal_parts_dispersion.xz"))[seed],
            seed,
            "balanced",
        )
        data = (
            read(Path(sys.argv[1]) / f"{seed}.xz")
            if len(sys.argv) > 1
            else read(Path("normal_parts_remnant.xz"))[seed]
        )
        for mode in ("before", "bright", "fine", "both"):
            updated = {**rows, "screw_bag": replay(rows["screw_bag"], data, mode)}
            print(seed, mode, describe(updated["screw_bag"]), describe(pooled(updated)))
