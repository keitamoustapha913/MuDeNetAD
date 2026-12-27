"""Audit surface proposals against previous five-product predictions."""

import json
import lzma
import math
import sys
from pathlib import Path

from .flank_results import read, validate
from .recount_results import report
from .relink_results import current as previous
from .rupture import limits

ARCHIVE = Path("normal_parts_rupture.xz")


def replay(rows, data, expected, mode="full"):
    if data.keys() != expected:
        raise ValueError("Different material coverage")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        cut = limits(r["cal"])
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different photo coverage")
        for k, (truth, options) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if len(options) != 2:
                raise ValueError("Missing surface comparison")
            for j, (score, hit, area) in enumerate(options):
                validate([truth, hit, area], truth)
                if not math.isfinite(score) or score < 0 or bool(score) != bool(area):
                    raise ValueError("Invalid surface response")
                if j == int(mode == "full") and score > cut[j] and not old[2]:
                    out[n][k] = [truth, hit, area]
    return out


def eligible(seed):
    return set(read(Path("normal_parts_blemish.xz"))[seed])


def current(seed):
    return replay(previous(seed), read(ARCHIVE)[seed]["paired"], eligible(seed))


if __name__ == "__main__":
    records = {} if len(sys.argv) > 1 else read(ARCHIVE)
    for seed in ("42", "7"):
        rows = previous(seed)
        products = eligible(seed)
        if len(sys.argv) > 1:
            records[seed] = {
                kind: {
                    n: read(Path(sys.argv[1]) / f"{n}{seed}_{kind}.xz")
                    for n in products
                }
                for kind in ("paired", "flat")
            }
        for kind in ("flat", "paired"):
            for mode in ("raw", "full"):
                report(
                    seed,
                    rows,
                    replay(rows, records[seed][kind], products, mode),
                    kind + "_" + mode,
                )
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
