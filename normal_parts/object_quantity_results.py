"""Replay new object predictions on the standalone signed and detail experiment."""

import sys
from pathlib import Path

from .fixed_detail_results import describe, fill_silent, pooled, prefer_detail, read
from .verified_pair_results import validate


def baseline(seed):
    signed = read(Path("normal_parts_signed_quantity.xz"))[seed]
    detail = read(Path("normal_parts_detail_displacement.xz"))[seed]
    result = {}
    for n, r in signed.items():
        empty = {k: [t, 0, 0] for k, (t, _) in r["images"].items()}
        old = fill_silent(empty, r, "base_signed")
        new = fill_silent(empty, detail[n], "absent_expanded")
        result[n] = {
            k: new[k]
            if new[k][2] and prefer_detail(r["signs"].get(k, {}).get("base"))
            else row
            for k, row in old.items()
        }
    return result


def compare(rows, data):
    if rows.keys() != data.keys():
        raise ValueError("Different collection coverage")
    for mode in (
        "before",
        "short",
        "extra",
        "substitution",
        "visible",
        "stable",
        "silent",
        "inventory",
        "average",
        "layout",
        "average_confident",
        "layout_confident",
        "combined_average",
        "combined_layout",
        "combined_confident",
    ):
        result = {}
        for n, r in data.items():
            old = rows[n]
            result[n] = old.copy()
            if r is None:
                continue
            if r["images"].keys() != old.keys():
                raise ValueError("Different photo coverage")
            for k, (truth, opts) in r["images"].items():
                validate(old[k], truth)
                if mode == "silent" and old[k][2]:
                    continue
                names = {
                    "inventory": ["short", "extra", "stable"],
                    "silent": ["stable"],
                    "combined_average": ["short", "average"],
                    "combined_layout": ["short", "layout"],
                    "combined_confident": ["short", "layout_confident"],
                }.get(mode, [mode])
                for name in names:
                    if name in opts:
                        result[n][k] = [truth, *opts[name]]
                        validate(result[n][k], truth)
                        break
        print(mode, describe(pooled(result)), describe(result["screw_bag"]))


if __name__ == "__main__":
    data = read(
        Path(sys.argv[1] if len(sys.argv) > 1 else "normal_parts_object_quantity.xz")
    )
    for seed, records in data.items():
        print(seed)
        compare(baseline(seed), records)
