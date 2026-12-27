"""Reconstruct five-product counts from silent-image proposals."""

import json
import lzma
import sys
from pathlib import Path

from .local_hollow_results import baseline, describe, fill_silent, pooled, read

ARCHIVE = Path("normal_parts_scale_coherence.json.xz")


def previous(seed):
    rows = baseline(seed)
    prior = read(Path("normal_parts_companion.json.xz"))["0"]
    rows["breakfast_box"] = fill_silent(rows["breakfast_box"], prior, "paired42")
    return rows


def compare(rows, records, start):
    print("before", describe(pooled(rows)))
    for mode in (
        "mass",
        "peak",
        "joint",
        "loss",
        "confirmed",
        "extended",
        "union",
        "supported",
    ):
        new = {
            key: fill_silent(old, records[f"{key}_{start}_full"], mode)
            for key, old in rows.items()
        }
        print(mode, describe(pooled(new)))
        if mode in ("confirmed", "extended", "union", "supported"):
            for key, items in new.items():
                changed = {k: v for k, v in items.items() if v != rows[key][k]}
                if changed:
                    print(key, describe(items), changed)
    old = rows["breakfast_box"]
    for key in ("breakfast_box_42_position",):
        new = fill_silent(old, records[key], "supported")
        print(key, describe(new), {k: v for k, v in new.items() if v != old[k]})


if __name__ == "__main__":
    rows = previous(1042)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        keys = [f"{name}_{start}_full" for name in rows for start in (42, 13)] + [
            "breakfast_box_42_position",
        ]
        records = {k: read(folder / (k + ".xz")) for k in keys}
    else:
        records = read(ARCHIVE)
    for group, base in [(1042, rows), (42, previous(42))]:
        for start in (42, 13):
            print("group", group, "start", start)
            compare(base, records, start)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
