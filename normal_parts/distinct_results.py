"""Recount decisions after checking the support of surplus landmark hypotheses."""

import json
import lzma
import sys
from pathlib import Path

from .independent_results import SEEDS, collect, compare
from .substance_results import read


def validate(record):
    changed = set()
    if record["support"].keys() != {str(s) for s in SEEDS}:
        raise ValueError("Incomplete duplicate checks")
    for s, info in record["support"].items():
        limit = info["limit"]
        values = info["values"]
        if not all(0 <= v <= 1 for v in (limit, *values.values())):
            raise ValueError("Invalid projected overlap")
        cases = {k for k, v in values.items() if v > limit}
        changed.update(cases)
        print(s, round(limit, 4), len(values), sorted(cases))
    if changed != record["updates"].keys():
        raise ValueError("Missing or unexpected changes")


if __name__ == "__main__":
    path = Path("normal_parts_distinct_updates.json.xz")
    ref = read(Path("normal_parts_twelve_votes.json.xz"))
    if len(sys.argv) > 1:
        folder = Path(sys.argv[-1])
        record = collect(ref, *map(Path, sys.argv[1:]))
        record["support"] = {
            str(s): read(folder / f"overlap_{s}.json.xz") for s in SEEDS
        }
        for seed, info in record["support"].items():
            if {k for k, v in info["values"].items() if v > info["limit"]} != read(
                folder / f"guard_{seed}.json.xz"
            ).keys():
                raise ValueError("Edit mismatch")
    else:
        record = read(path)
    validate(record)
    compare(ref, record)
    if len(sys.argv) > 1:
        with lzma.open(path, "xt") as f:
            json.dump(record, f)
