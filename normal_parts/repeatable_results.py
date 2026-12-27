"""Audit predictions from coarse regions and learned subdivisions."""

import json
import lzma
import sys
from pathlib import Path

from .mode_islands_results import apply, baseline, describe, pooled, read, validate


def previous(seed):
    return apply(
        baseline(seed),
        read(Path("normal_parts_mode_islands.xz"))[seed],
        "conflict+drift",
    )


def replay(rows, records, key, merge):
    if rows.keys() != records.keys():
        raise ValueError("Different collection coverage")
    out = {n: r.copy() for n, r in rows.items()}
    for n, r in records.items():
        if r is None:
            continue
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different image coverage")
        for k, (truth, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if key not in opts:
                continue
            new = [truth, *opts[key]]
            validate(new, truth)
            if (
                merge == "replace"
                or not old[2]
                or (merge == "smaller" and new[2] < old[2])
            ):
                out[n][k] = new
    return out


if __name__ == "__main__":
    path = Path("normal_parts_repeatable.xz")
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        if len(sys.argv) > 1:
            data[seed] = {
                name: read(Path(sys.argv[1]) / f"{name}{seed}.xz") for name in rows
            }
        print(seed, "before", describe(pooled(rows)), describe(rows["breakfast_box"]))
        for merge in ("replace", "smaller", "silent"):
            for method in ("whole", "learned", "core", "either", "common"):
                factors = [1, 1.25, 1.5, 2]
                if method in ("core", "either", "learned"):
                    factors.append("dominant")
                for factor in factors:
                    key = f"{method}_{factor}"
                    new = replay(rows, data[seed], key, merge)
                    print(
                        seed,
                        merge,
                        key,
                        describe(pooled(new)),
                        describe(new["breakfast_box"]),
                    )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
