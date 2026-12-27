"""Measure standalone detail localization and replacement of quantity warnings."""

import sys
from pathlib import Path

from .detail_displacement import prefer_detail
from .masked_mosaic_results import describe, fill_silent, pooled, read


def compare(records, prior, kinds=("contrast", "learned")):
    if records.keys() != prior.keys():
        raise ValueError("Different collection coverage")
    for kind in kinds:
        before = {}
        proposals = {}
        for name, r in records.items():
            empty = {k: [t, 0, 0] for k, (t, _) in prior[name]["images"].items()}
            proposals[name] = fill_silent(empty, r, kind)
            before[name] = fill_silent(empty, prior[name], "base_signed")
        for mode in (
            "before",
            "alone",
            "replace",
            "smaller",
            "silent",
            "surplus",
            "preserve",
        ):
            rows = {}
            wins = []
            losses = []
            for n, row in before.items():
                rows[n] = {}
                for k, old in row.items():
                    new = proposals[n][k]
                    active = new[2] > 0
                    use = {
                        "before": False,
                        "alone": True,
                        "replace": active,
                        "smaller": active and new[2] < old[2],
                        "silent": active and not old[2],
                        "preserve": active
                        and prefer_detail(prior[n]["signs"].get(k, {}).get("base")),
                        "surplus": active
                        and prior[n]["signs"].get(k, {}).get("base") is False,
                    }[mode]
                    rows[n][k] = new if use else old
                    if use and new[1] and not old[1]:
                        wins.append((n, k))
                    if use and old[1] and not new[1]:
                        losses.append((n, k))
            print(
                kind,
                mode,
                describe(pooled(rows)),
                describe(rows["pushpins"]),
                len(wins),
                len(losses),
            )
            if mode == "replace":
                print(
                    "recovered pushpins",
                    [k for n, k in wins if n == "pushpins" and k.startswith("logical")],
                )


if __name__ == "__main__":
    data = read(
        Path(sys.argv[1] if len(sys.argv) > 1 else "normal_parts_fixed_detail.xz")
    )
    original = read(Path("normal_parts_signed_quantity.xz"))
    for seed, records in data.items():
        print(seed)
        compare(records, original[seed])
