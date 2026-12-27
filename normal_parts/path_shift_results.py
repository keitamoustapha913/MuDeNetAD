"""Replay saved connector proposals only when the earlier detector was silent."""

from pathlib import Path

from .attachment_extent_results import describe, paired
from .filament_results import pooled, products, replay
from .substance_results import read
from .verified_pair_results import validate


def apply_shift(old, record, variant="learned"):
    if set(old) != set(record["images"]):
        raise ValueError("Different connector test sets")
    new = old.copy()
    for key, (truth, options) in record["images"].items():
        if truth != old[key][0]:
            raise ValueError("Different reference masks")
        if not old[key][2] and variant in options:
            row = [truth, *options[variant]]
            validate(row, truth)
            new[key] = row
    return new


if __name__ == "__main__":
    saved = read(Path("normal_parts_filament.json.xz"))
    repairs = read(Path("normal_parts_attachment_extent.json.xz"))
    checks = read(Path("normal_parts_path_shift.json.xz"))
    for seed in [1042, 42]:
        prev = {
            name: replay(rows, saved[name], "confident")
            for name, rows in products(seed).items()
        }
        prev["screw_bag"] = paired(prev["screw_bag"], repairs["42"], repairs["7"])
        old = prev["splicing_connectors"]
        print(seed, "before", describe(old), describe(pooled(prev)))
        for start, record in checks.items():
            for method in ("raw_learned", "center", "learned"):
                new = apply_shift(old, record, method)
                print(
                    seed,
                    start,
                    method,
                    describe(new),
                    describe(pooled(prev | {"splicing_connectors": new})),
                    [k for k in old if old[k] != new[k]],
                )
