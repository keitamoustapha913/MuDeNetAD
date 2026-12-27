"""Replay texture proposals against fixed upstream warnings."""

import json
import lzma
import sys
from pathlib import Path

from .five_product_audit import COUNTS, audit
from .quorum_results import current as before

ARCHIVE = Path("normal_parts_quiet.xz")
SEEDS = ("42", "7")


def strength(features, localized):
    area, rank, share, _ = features
    if not localized:
        return area
    return area * rank * share


def replay(rows, records, localized):
    out = {n: d.copy() for n, d in rows.items()}
    for n, d in rows.items():
        cal, images = records[n]
        if images.keys() != {k for k, v in d.items() if v[2] >= 10000}:
            raise ValueError("Missing or unexpected large warning")
        cutoff = max(strength(v, localized) for v in cal)
        for k, r in images.items():
            features = r[:4]
            t, h, p = r[4:]
            if t != d[k][0] or not 0 <= h <= min(t, p):
                raise ValueError("Inconsistent proposal")
            if strength(features, localized) > cutoff and p < d[k][2]:
                out[n][k] = (t, h, p)
    return out


def report(rows, records):
    damaged = [
        v
        for d in rows.values()
        for k, v in d.items()
        if k.startswith("structural_anomalies/")
    ]
    missed = sum(h == 0 for t, h, p in damaged)
    short = sum((t - h) / (t + p) for t, h, p in damaged if h)
    extra = sum((p - h) / (t + p) for t, h, p in damaged if h)
    print(
        "loss from misses, incomplete coverage, extra pixels",
        missed,
        round(short, 2),
        round(extra, 2),
    )
    print("eligible", sum(len(images) for cal, images in records.values()))
    for localized in (False, True):
        new = replay(rows, records, localized)
        changes = [
            (n, k)
            for n, d in new.items()
            for k, v in d.items()
            if tuple(v) != tuple(rows[n][k])
        ]
        print("localized", localized, "changed", len(changes))
        for n, g, (score, mean, misses, alarms, ok) in audit(new):
            if n == "all":
                print(g, round(score, 3), round(mean, 3), misses, alarms)
        gains = 0
        for n, k in changes:
            t, h, p = rows[n][k]
            _, hit, pred = new[n][k]
            gains += hit * (t + p) > h * (t + pred)
        print("improved", gains)


if __name__ == "__main__":
    rows = {s: before(s) for s in SEEDS}
    if sys.argv[1:] == ["--baseline"]:
        json.dump(rows, sys.stdout)
        sys.exit()
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        records = {
            s: {n: json.loads((folder / f"{n}_{s}.json").read_text()) for n in COUNTS}
            for s in SEEDS
        }
    else:
        with lzma.open(ARCHIVE, "rt") as f:
            records = json.load(f)
    for s in SEEDS:
        print(s)
        report(rows[s], records[s])
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
