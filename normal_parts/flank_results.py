"""Recompute the effect of one shared CNN from saved per-image proposals."""

import json
import lzma
import sys
from pathlib import Path

from .blemish_results import baseline, compare, read, validate
from .five_product_audit import audit
from .flank import accept, limits


def previous(seed):
    return compare(
        baseline(seed),
        read(Path("normal_parts_blemish.xz"))[seed],
        read(Path("normal_parts_dispersion.xz"))[seed],
    )


def replay(rows, data, mode="mass"):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    out = {}
    for n, old in rows.items():
        images = data[n]["images"]
        if old.keys() != images.keys():
            raise ValueError("Different photos")
        cutoffs = limits(data[n]["cal"])
        out[n] = old.copy()
        for k, (truth, hit, pred, stats) in images.items():
            validate(old[k], truth)
            validate([truth, hit, pred], truth)
            if accept(stats, cutoffs, old[k][2], mode):
                out[n][k] = [truth, hit, pred]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_flank.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        if len(sys.argv) > 1:
            records[seed] = {n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in rows}
        for mode in ("mass", "confidence", "both"):
            out = replay(rows, records[seed], mode)
            print(
                seed,
                mode,
                [
                    (n, k, v)
                    for n, d in out.items()
                    for k, v in d.items()
                    if v != rows[n][k]
                ],
            )
            for n, g, result in audit(out):
                if n == "all" or not result[-1]:
                    print(n, g, result)
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
