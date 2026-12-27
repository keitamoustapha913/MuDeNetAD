"""Check control counts and score the same images across both projection rules."""

import sys
from pathlib import Path

from .masked_mosaic_results import describe, fill_silent, pooled, read


def compare(records, control):
    if records.keys() != control.keys():
        raise ValueError("Different collection coverage")
    for name, r in records.items():
        for k, (truth, opts) in r["images"].items():
            ref, old = control[name]["images"][k]
            if truth != ref or opts.get("base_broad") != old.get("learned_support1"):
                raise ValueError("Control changed")
    for kind in ("base", "net"):
        for method in ("broad", "signed", "free", "reverse"):
            mode = f"{kind}_{method}"
            rows = {}
            for name, r in records.items():
                empty = {k: [t, 0, 0] for k, (t, _) in control[name]["images"].items()}
                rows[name] = fill_silent(empty, r, mode)
            print(mode, describe(pooled(rows)), describe(rows["screw_bag"]))
            if method == "signed":
                for name, row in rows.items():
                    print(name, describe(row))
        bag = records["screw_bag"]
        for sign in (True, False):
            sizes = [
                bag["images"][k][0]
                for k, options in bag["signs"].items()
                if k.startswith("logical_anomalies/") and options.get(kind) is sign
            ]
            print(
                kind,
                "deficit" if sign else "surplus",
                len(sizes),
                sum(sizes) / max(len(sizes), 1),
            )


if __name__ == "__main__":
    data = read(
        Path(sys.argv[1] if len(sys.argv) > 1 else "normal_parts_signed_quantity.xz")
    )
    original = read(Path("normal_parts_fine_quantities.xz"))
    for seed, records in data.items():
        print(seed)
        compare(records, original[seed + "_early"])
