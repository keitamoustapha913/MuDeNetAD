"""Audit inventory corrections separately from the damage detector."""

import json
import lzma
import math
import sys
from pathlib import Path

from .familiar_results import current as previous
from .flank_results import read, validate
from .recount import accept


def replay(rows, data, mode="full"):
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different inventory photos")
        for k, (truth, stats, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if (
                len(stats) != 4
                or type(stats[0]) is not bool
                or not all(math.isfinite(x) for x in stats[1:])
            ):
                raise ValueError("Invalid inventory evidence")
            if opts.keys() != ({"area", "free"} if stats[0] else set()):
                raise ValueError("Different inventory candidates")
            for v in opts.values():
                validate([truth, *v], truth)
            if accept(stats, old[2], "full" if mode == "area" else mode):
                out[n][k] = [truth, *opts["area" if mode == "area" else "free"]]
    return out


def current(seed):
    data = read(Path("normal_parts_recount.xz"))[seed]
    if data.keys() != read(Path("normal_parts_motif_damage.xz"))[seed].keys():
        raise ValueError("Different mobile collections")
    return replay(previous(seed), data)


def report(seed, rows, out, mode):
    from .five_product_audit import audit

    print(
        seed,
        mode,
        [(n, k, v) for n, d in out.items() for k, v in d.items() if rows[n][k] != v],
    )
    for n, g, result in audit(out):
        if n == "all" or rows[n] != out[n] or not result[-1]:
            print(n, g, result)


if __name__ == "__main__":
    path = Path("normal_parts_recount.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        eligible = read(Path("normal_parts_motif_damage.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in eligible
            }
        if records[seed].keys() != eligible.keys():
            raise ValueError("Different mobile collections")
        for mode in ("counts", "support", "area", "full"):
            report(seed, rows, replay(rows, records[seed], mode), mode)
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
