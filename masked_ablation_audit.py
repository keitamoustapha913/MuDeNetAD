"""Check compression and position experiments against prior fits."""

import json
import sys
from pathlib import Path

from masked_excess_audit import verify
from masked_inventory_audit import summarize
from masked_partition_audit import collect, load


def match(rows, prior, index):
    refs = {(r[0], r[1]): r for r in prior}
    for r in rows:
        old = refs[r[0], r[1]]
        if (
            r[:5] != old[:5]
            or r[5][0] != old[5][index]
            or r[6]["context"] != old[6]["context"]
        ):
            raise ValueError("Earlier fit changed")


def audit(rows, lines, study):
    original = load("masked_inventory_results.txt")
    prior = [
        (c, r)
        for mode, c, r in load("masked_partition_results.txt")
        if mode == "learned"
    ]
    learned = [r for c, r in prior]
    if study == "spatial":
        groups = collect(
            [(m, 0.0, r) for m, r in rows], original, ("learned", "squares")
        )
        match(groups["squares"], original, 1)
        match(groups["learned"], learned, 1)
        positions = {}
        for m, r in rows:
            key = r[0], r[1]
            statistics = r[5][1], r[6]["position"]
            if positions.setdefault(key, statistics) != statistics:
                raise ValueError("Position control changed with grouping")
        methods = ("context", "position", "position_context")
    elif study == "compression":
        groups = collect(rows, original, ("learned", "direct"))
        agreement = {(r[0], r[1]): c for c, r in prior}
        for mode, c, r in rows:
            if mode == "learned" and c != agreement[r[0], r[1]]:
                raise ValueError("Different neighbor agreement")
        verify(groups["learned"], learned)
        match(groups["learned"], learned, 1)
        groups["squares"] = load("masked_excess_results.txt")
        verify(groups["squares"], original)
        methods = ("context", "grown", "excess", "excess_grown", "region")
    else:
        raise ValueError("Unknown study")
    for mode, data in groups.items():
        for result in summarize(data, lines, methods=methods):
            yield [mode, *result]


if __name__ == "__main__":
    for result in audit(
        load(sys.argv[2]),
        Path("paired_fresh_42.txt").read_text().splitlines(),
        sys.argv[1],
    ):
        print(json.dumps(result, allow_nan=False))
