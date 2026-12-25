"""Audit replacement of compact-part decisions with the continuous balance model."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize


def replay(run, previous, mode):
    """Reuse the two-population scan's area estimates for its unchanged shortages."""
    if run["images"].keys() != previous.keys():
        raise ValueError("Different image set")
    rows = {}
    for key, (t, masks) in run["images"].items():
        old = previous[key]
        if t != old["truth"]:
            raise ValueError("Different annotation")
        # Confirm identical decisions before reusing a previously computed
        # empty-space mask. Neither the decision nor the region depends on truth.
        conflict = "normal" in masks and "count" not in masks
        if conflict != bool(old["inventory"][1] and not old["count"][1]):
            raise ValueError("Changed substitution decision")
        if old["count"][1]:
            pred = old["count"]
        elif conflict:
            pred = old["inventory"]
        else:
            pred = masks.get(mode, [0, 0])
        rows[key] = [t, *pred]
    return summarize(rows)


def collect(directory, root):
    prior = json.loads((root / "normal_parts_mobile_scan_results.json").read_text())[
        "screw_bag"
    ]
    archive = {}
    for seed, old in prior.items():
        run = json.loads((directory / f"{seed}.json").read_text())
        run["replay"] = {
            mode: replay(run, old["images"], mode)
            for mode in ("all", "best", "restore", "novel")
        }
        archive[seed] = run
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            collect(args.directory, Path(".")), separators=(",", ":"), allow_nan=False
        )
    )
