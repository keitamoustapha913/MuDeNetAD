"""Replay new reflection proposals on images with no previous warning."""

import json
import lzma
import sys
from pathlib import Path

from .scale_coherence_results import (
    ARCHIVE,
    describe,
    fill_silent,
    pooled,
    previous,
    read,
)

RESULT = Path("normal_parts_luster.json.xz")


def baseline(group):
    records = read(ARCHIVE)
    return {
        name: fill_silent(rows, records[name + "_42_full"], "supported")
        for name, rows in previous(group).items()
    }


def compare(rows, data, start):
    print("before", describe(pooled(rows)))
    for mode in ("raw", "first", "second", "average", "shared", "body", "line", "soft"):
        new = {
            key: fill_silent(old, data[f"{key}_{start}"], mode)
            for key, old in rows.items()
        }
        print(mode, describe(pooled(new)))
        if mode in ("line", "body", "soft"):
            for key, updated in new.items():
                changed = {k: v for k, v in updated.items() if v != rows[key][k]}
                if changed:
                    print(key, describe(updated), changed)


if __name__ == "__main__":
    rows = baseline(1042)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        data = {
            f"{k}_{s}": read(folder / f"{k}_{s}.xz") for k in rows for s in (42, 13)
        }
    else:
        data = read(RESULT)
    for group, base in [(1042, rows), (42, baseline(42))]:
        for start in (42, 13):
            print(group, start)
            compare(base, data, start)
    if len(sys.argv) > 1:
        with lzma.open(RESULT, "wt") as f:
            json.dump(data, f, allow_nan=False)
