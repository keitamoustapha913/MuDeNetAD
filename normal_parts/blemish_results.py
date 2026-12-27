"""Audit material surface corrections against the five-product benchmark."""

import json
import lzma
import sys
from pathlib import Path

from .blemish import choose, limits_from
from .mobile_wear_results import describe, pooled, previous, read, replay, validate


def baseline(seed):
    return replay(previous(seed), read(Path("normal_parts_mobile_wear.xz"))[seed])


def compare(rows, data, regions, mode="full"):
    if data.keys() != regions.keys():
        raise ValueError("Different material collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        limits = limits_from(r["cal"])
        old = regions[n]["images"]
        if rows[n].keys() != r["images"].keys() or old.keys() != r["images"].keys():
            raise ValueError("Different images")
        for k, (truth, stats, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if old[k][0] != truth or len(stats) != 12:
                raise ValueError("Different material reference")
            expected = set()
            for name, start, end in [
                ("combined", 0, 6),
                ("neural", 6, 9),
                ("texture", 9, 12),
            ]:
                if any(stats[start:end] > limits[start:end]):
                    expected.add(name)
                    if name == "combined":
                        expected.update(["tight", "wide"])
            if opts.keys() != expected:
                raise ValueError("Different blemish proposals")
            for pair in opts.values():
                validate([truth, *pair], truth)
            native = {
                v[1] for name, v in old[k][2].items() if name.startswith("native_")
            }
            key = choose(
                {name: v[1] for name, v in opts.items()}, rows[n][k][2], native, mode
            )
            if key:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_blemish.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        regions = read(Path("normal_parts_dispersion.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in regions
            }
        for mode in (
            "before",
            "neural",
            "texture",
            "empty",
            "unguarded",
            "local",
            "tight",
            "wide",
            "full",
        ):
            out = compare(rows, records[seed], regions, mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in regions},
            )
            if mode == "full":
                print(
                    [
                        (k, v)
                        for n in regions
                        for k, v in out[n].items()
                        if v != rows[n][k]
                    ]
                )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
