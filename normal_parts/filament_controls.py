"""Recount the detector comparisons on paired saved outputs."""

import json
import lzma
import sys
from pathlib import Path

from .filament_results import products, replay
from .independent_results import brief
from .substance_results import read, summarize


def controls(root, records):
    before = products(1042)
    full = read(root / "normal_parts_filament.json.xz")
    if set(records) != {"splicing_connectors", "pushpins", "breakfast_box"}:
        raise ValueError("Expected two calibration controls and one repeat")
    for name, record in records.items():
        repeat = name == "breakfast_box"
        if record.get("spatial", False) != repeat or record["seeds"] != (
            [13, 31] if repeat else [42, 7]
        ):
            raise ValueError("Wrong comparison or training starts")
        old = before[name]
        for tag, data in [("control", record), ("main", full[name])]:
            for mode in (0, 1, "union", "supported", "extend", "confident"):
                new = replay(old, data, mode)
                print(
                    name,
                    tag,
                    mode,
                    brief(summarize(new)),
                    [k for k in old if old[k] != new[k]],
                )


if __name__ == "__main__":
    path = Path("normal_parts_filament_controls.json.xz")
    if len(sys.argv) > 1:
        records = {p.name.split(".")[0]: read(p) for p in map(Path, sys.argv[1:])}
        controls(Path("."), records)
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
    else:
        controls(Path("."), read(path))
