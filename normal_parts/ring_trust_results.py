"""Audit unchanged proposals and compare learned reliability to strength controls."""

import json
import lzma
import sys
from math import isfinite
from pathlib import Path

from .ring_exchange_results import describe, pooled, prior, read
from .verified_pair_results import validate


def audit(record, old):
    limit, qmax = record["limits"]
    if not (isfinite(limit) and limit >= 0 and 0 <= qmax <= 1):
        raise ValueError("Invalid limits")
    if set(record["images"]) != set(old):
        raise ValueError("Image coverage changed")
    for k, (truth, opts, mass, q) in record["images"].items():
        if not (isfinite(mass) and mass >= 0 and 0 <= q <= 1 and truth == old[k][0]):
            raise ValueError("Scores or truth changed")
        if set(opts) != ({"24min"} if mass > limit else set()):
            raise ValueError("Inconsistent calibration")
        if opts:
            validate([truth, *opts["24min"]], truth)


def compare(rows, data):
    if data.keys() != rows.keys():
        raise ValueError("Product coverage changed")
    for name, r in data.items():
        audit(r, rows[name])
    for mode in ("all", "double", "calibrated", "half", "both"):
        new = {n: r.copy() for n, r in rows.items()}
        changed = []
        for n, r in data.items():
            cut, qmax = r["limits"]
            for k, (t, opts, mass, q) in r["images"].items():
                area = rows[n][k][2]
                if not opts or not area or opts["24min"][1] <= 2 * area:
                    continue
                if {
                    "all": True,
                    "double": mass > 2 * cut,
                    "calibrated": q > qmax,
                    "half": q > 0.5,
                    "both": q > max(0.5, qmax),
                }[mode]:
                    new[n][k] = [t, *opts["24min"]]
                    changed.append((n, k, round(q, 3), round(mass / cut, 2), new[n][k]))
        passed = sum(
            x > cut
            for row in new.values()
            for x, cut in zip(describe(row)[:3], (80, 85, 80), strict=True)
        )
        print(
            mode,
            len(changed),
            passed,
            describe(pooled(new)),
            changed if len(changed) < 10 else sorted(changed, key=lambda t: -t[2])[:5],
        )


if __name__ == "__main__":
    base = prior(1042)
    if len(sys.argv) > 1:
        data = {
            n: json.loads(Path(sys.argv[1] + n + ".json").read_text()) for n in base
        }
    else:
        data = read(Path("normal_parts_ring_trust.json.xz"))
    original = read(Path("normal_parts_ring_exchange.json.xz"))
    for n, r in data.items():
        if r["limits"][0] != original[n]["limits"]["24min"]:
            raise ValueError("Different cutoff")
        for k, (t, opts, *_) in r["images"].items():
            ref, allopts = original[n]["images"][k]
            if t != ref or opts.get("24min") != allopts.get("24min"):
                raise ValueError("Different proposals")
    compare(base, data)
    compare(prior(42), data)
    if len(sys.argv) > 1:
        with lzma.open("normal_parts_ring_trust.json.xz", "wt") as f:
            json.dump(data, f, allow_nan=False)
