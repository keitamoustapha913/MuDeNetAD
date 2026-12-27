"""Measure the hollow detector on the saved five-product predictions."""

import json
import lzma
import sys
from pathlib import Path

from .attachment_extent_results import describe, paired
from .filament_results import pooled, products, replay
from .path_shift_results import apply_shift as fill_silent
from .substance_results import read

ARCHIVE = Path("normal_parts_local_hollow.json.xz")


def baseline(seed):
    saved = read(Path("normal_parts_filament.json.xz"))
    rows = {
        name: replay(old, saved[name], "confident")
        for name, old in products(seed).items()
    }
    edits = read(Path("normal_parts_attachment_extent.json.xz"))
    rows["screw_bag"] = paired(rows["screw_bag"], edits["42"], edits["7"])
    shift = read(Path("normal_parts_path_shift.json.xz"))
    rows["splicing_connectors"] = fill_silent(rows["splicing_connectors"], shift["42"])
    return rows


def compare(rows, records):
    print("before", describe(pooled(rows)))
    # A nonempty disk encodes every accepted location even if color segmentation is empty.
    for name, old in rows.items():
        disks = fill_silent(old, records[name], "full_disk")
        if name != "breakfast_box" and disks != old:
            raise ValueError(f"Missing extent evaluation for {name}")
    record = records["extent"]
    if record["limits"] != records["breakfast_box"]["limits"]:
        raise ValueError("Detector calibration changed during refit")
    for start in ("42", "7"):
        old = rows["breakfast_box"]
        new = fill_silent(old, record, start)
        print(
            "extent",
            start,
            describe(new),
            describe(pooled(rows | {"breakfast_box": new})),
        )
    for mode in ("held", "full", "full_margin", "full_disk"):
        new = {key: fill_silent(old, records[key], mode) for key, old in rows.items()}
        for name, updated in new.items():
            changes = {k: v for k, v in updated.items() if v != rows[name][k]}
            if changes:
                print(name, mode, describe(updated), changes)
        print(mode, describe(pooled(new)))


if __name__ == "__main__":
    rows = baseline(1042)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        files = [
            *rows,
            "extent",
            "repeat",
            "breakfast_box_42_False",
            "breakfast_box_42_True",
            "breakfast_box_13_True",
        ]
        records = {key: read(folder / (key + ".xz")) for key in files}
    else:
        records = read(ARCHIVE)

    old = rows["breakfast_box"]
    for start in ("42", "7"):
        print("repeat", start, describe(fill_silent(old, records["repeat"], start)))
    for key, record in records.items():
        if key.startswith("breakfast_box_"):
            for mode in ("held", "full"):
                print(key, mode, describe(fill_silent(old, record, mode)))
    compare(rows, records)
    compare(baseline(42), records)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
