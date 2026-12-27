"""Audit material and inventory warnings against the preceding five collections."""

import json
import lzma
import sys
from pathlib import Path

from .layer_extent_results import (
    apply,
    baseline,
    describe,
    pooled,
    read,
    replay,
    validate,
)


def previous(seed):
    rows = apply(baseline(seed), read(Path("normal_parts_bridge.xz"))[seed], "all")
    return replay(
        rows, read(Path("normal_parts_layer_extent.xz"))[seed], seed, "change"
    )


def update(rows, records, seed, keys):
    control = read(Path("normal_parts_repeatable.xz"))[seed]
    if set(records) != {n for n, r in control.items() if r is not None}:
        raise ValueError("Different collection coverage")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in records.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different images")
        for k, (truth, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if rows[n][k][2] and k not in r["refine"]:
                continue
            for key in keys.split("+"):
                if key in opts:
                    out[n][k] = [truth, *opts[key]]
                    validate(out[n][k], truth)
                    break
    return out


if __name__ == "__main__":
    path = Path("normal_parts_intruder.xz")
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        if len(sys.argv) > 1:
            data[seed] = read(Path(sys.argv[1]) / f"{seed}.xz")
        for key in [
            "before",
            "wide_2",
            "local_wide_2",
            "type",
            "empty",
            "inventory",
            "local_wide_2+inventory",
            "local_wide_1.5+inventory",
            "local_max_2+inventory",
            "local_wide_2+type+empty",
            "local_max_2+type+empty",
        ]:
            new = update(rows, data[seed], seed, key)
            print(seed, key, describe(pooled(new)), describe(new["breakfast_box"]))
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
