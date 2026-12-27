"""Compare the hand-coded contrast check with a contextual classifier."""

import json
import lzma
import sys
from pathlib import Path

from .luster_results import RESULT, baseline, describe, fill_silent, pooled, read

ARCHIVE = Path("normal_parts_glint.json.xz")


def compare(rows, data, start):
    earlier = read(RESULT)
    for mode in (
        "before",
        "first",
        "second",
        "average",
        "average_soft",
        "shared",
        "shared_soft",
    ):
        new = {}
        for name, old in rows.items():
            key = f"{name}_{start}"
            new[name] = fill_silent(
                old,
                earlier[key] if mode == "before" else data[key],
                "soft" if mode == "before" else mode,
            )
        print(mode, describe(pooled(new)))
        if mode in ("average", "shared", "shared_soft"):
            for name, r in new.items():
                changed = {k: v for k, v in r.items() if v != rows[name][k]}
                if changed:
                    print(name, describe(r), changed)


if __name__ == "__main__":
    rows = baseline(1042)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        data = {
            f"{k}_{s}": read(folder / f"{k}_{s}.xz") for k in rows for s in (42, 13)
        }
    else:
        data = read(ARCHIVE)
    for group, base in [(1042, rows), (42, baseline(42))]:
        for start in (42, 13):
            print(group, start)
            compare(base, data, start)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(data, f, allow_nan=False)
