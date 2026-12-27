"""Reconcile paired-start masks and compare validation margins on fixed upstream rows."""

import json
import lzma
import sys
from pathlib import Path

from .exemplar_results import ARCHIVE as FIRST
from .exemplar_results import MODES, ORIGINAL, before, calibrate, compact, read, verify
from .five_product_audit import COUNTS, audit
from .quorum import choose, robust_margin, shared_margin

ARCHIVE = Path("normal_parts_quorum.xz")
PARTNERS = {"42": "13", "7": "31"}


def margin(records, estimator=shared_margin):
    return estimator(
        r[m]["cal"] for record in records for r in record.values() for m in MODES
    )


def replay(rows, reference, records, cutoff):
    checked = [
        verify(rows, reference[m], {n: v[m] for n, v in record.items()})
        for record in records
        for m in MODES
    ]
    out = {n: d.copy() for n, d in rows.items()}
    for n, d in rows.items():
        scans = [record[n][m] for record in records for m in MODES]
        cuts = [calibrate(r["cal"]) for r in scans]
        for k, old in d.items():
            if old[2]:
                continue
            choice = choose([r["images"][k] for r in scans], cuts, cutoff)
            if choice is not None:
                scan, j = choice
                out[n][k] = checked[scan][n][k][j]
    return out


def misses(rows):
    return {
        (n, k)
        for n, d in rows.items()
        for k, v in d.items()
        if k.startswith("structural_anomalies/") and not v[1]
    }


def report(rows, ref, original, extra):
    sets = {}
    for name, records in [
        ("first", [original]),
        ("second", [extra]),
        ("both", [original, extra]),
    ]:
        for policy, cutoff in (
            ("fixed", 1.4),
            ("estimated", margin(records)),
            ("guarded", margin(records, robust_margin)),
        ):
            out = replay(rows, ref, records, cutoff)
            scores = list(audit(out))
            result = next(
                v for n, g, v in scores if n == "all" and g == "structural_anomalies"
            )
            changed = [
                (n[:3], k, v)
                for n, d in out.items()
                for k, v in d.items()
                if v != rows[n][k]
            ]
            passed = sum(n != "all" and v[-1] for n, g, v in scores)
            sets[name, policy] = misses(out)
            print(name, policy, round(cutoff, 5), result, passed, changed, flush=True)
    return sets


def current(seed):
    record = read(FIRST)[seed]
    return replay(
        before(seed), read(ORIGINAL)[seed], [record], margin([record], robust_margin)
    )


if __name__ == "__main__":
    refs, first = read(ORIGINAL), read(FIRST)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        extra = {
            s: {n: compact(read(folder / f"{n}{s}_dist.xz")) for n in COUNTS}
            for s in PARTNERS.values()
        }
    else:
        extra = read(ARCHIVE)
    failures = []
    for seed, partner in PARTNERS.items():
        print(seed, partner, flush=True)
        failures.append(report(before(seed), refs[seed], first[seed], extra[partner]))
    a, b = failures
    for variant in a:
        print(
            variant,
            "shared misses",
            len(a[variant] & b[variant]),
            "only A",
            sorted(a[variant] - b[variant]),
            "only B",
            sorted(b[variant] - a[variant]),
        )
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(extra, f, allow_nan=False)
