"""Audit missed ingredients without removing existing warnings."""

import json
import lzma
import sys
from pathlib import Path

from .ingredient import FACTORS, METHODS
from .repeatable_results import describe, pooled, previous, read, replay


def baseline(seed):
    control = read(Path("normal_parts_repeatable.xz"))[seed]
    return replay(previous(seed), control, "core_1", "replace"), control


def augment(rows, control, records, key):
    if set(records) != {n for n, r in control.items() if r is not None}:
        raise ValueError("Different material coverage")
    return replay(rows, {n: records.get(n) for n in rows}, key, "silent")


if __name__ == "__main__":
    path = Path("normal_parts_ingredient.xz")
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows, control = baseline(seed)
        if len(sys.argv) > 1:
            data[seed] = read(Path(sys.argv[1]) / f"{seed}.xz")
        print(seed, "before", describe(pooled(rows)), describe(rows["breakfast_box"]))
        for method in METHODS:
            for factor in FACTORS:
                for both in (True, False):
                    key = f"{method}_{factor}_{both}"
                    new = augment(rows, control, data[seed], key)
                    print(
                        seed, key, describe(pooled(new)), describe(new["breakfast_box"])
                    )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
