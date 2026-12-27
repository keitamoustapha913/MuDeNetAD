"""Measure incremental benefit on the set B replay, including all normal photos."""

import json
import lzma
import sys
from pathlib import Path

from .context_calibration_results import (
    ARCHIVE,
    baseline,
    describe,
    fill_silent,
    filtered,
    pooled,
    read,
)


def prior(group):
    records = read(ARCHIVE)
    # Peak consensus had no additional eligible photos with the set B starts.
    return {
        name: fill_silent(old, filtered(records[f"{name}_1000"], 2), "limit_primary")
        for name, old in baseline(group).items()
    }


def compare(rows, data):
    print("before", describe(pooled(rows)))
    for mode in (
        "16first",
        "16second",
        "16mean",
        "16min",
        "24first",
        "24second",
        "24mean",
        "24min",
    ):
        updated = {n: fill_silent(old, data[n], mode) for n, old in rows.items()}
        changed = {
            (n, k): v
            for n, row in updated.items()
            for k, v in row.items()
            if v != rows[n][k]
        }
        passed = sum(
            x > cut
            for row in updated.values()
            for x, cut in zip(describe(row)[:3], (80, 85, 80), strict=True)
        )
        print(
            mode,
            passed,
            describe(pooled(updated)),
            len(changed),
            [(n, k, v) for (n, k), v in changed.items() if v[1]],
        )


if __name__ == "__main__":
    rows = prior(1042)
    if len(sys.argv) > 1:
        data = {
            n: json.loads(Path(sys.argv[1] + n + ".json").read_text()) for n in rows
        }
    else:
        data = read(Path("normal_parts_ring_exchange.json.xz"))
    compare(rows, data)
    compare(prior(42), data)
    if len(sys.argv) > 1:
        with lzma.open("normal_parts_ring_exchange.json.xz", "wt") as f:
            json.dump(data, f, allow_nan=False)
