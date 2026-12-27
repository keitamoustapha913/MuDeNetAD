"""Measure selection on synthetic and real regions separately."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np
import torch

from .annulus_results import ARCHIVE as ORIGINAL
from .annulus_results import before
from .annulus_results import replay as previous
from .five_product_audit import COUNTS, audit
from .flank_results import read, validate
from .sieve import calibrate, choose, fit, normalize, score, training

ARCHIVE = Path("normal_parts_sieve.xz")


def verify(rows, data):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    for n, r in data.items():
        if rows[n].keys() != r["test"].keys():
            raise ValueError("Different photos")
        if not r["cal"] or not r["normal"] or len(r["normal"]) != len(r["synthetic"]):
            raise ValueError("Missing normals")
        for k, (truth, opts) in r["test"].items():
            validate(rows[n][k], truth)
        for t, opts in [*r["test"].values(), *r["synthetic"]]:
            for _, h, p in opts:
                validate([t, h, p], t)
        for group in [
            *r["normal"],
            *r["cal"],
            *[
                [x for x, _, _ in opts]
                for _, opts in [*r["test"].values(), *r["synthetic"]]
            ],
        ]:
            if len(group) > 5 or any(
                len(x) != 10 or min(x) < 0 or not np.isfinite(x).all() for x in group
            ):
                raise ValueError("Invalid features")


def replay(rows, data, seed, *, linear=False, exclude=True, local=False):
    verify(rows, data)
    scales = {n: normalize(r["normal"]) for n, r in data.items()}
    pairs = {n: training(r, scales[n]) for n, r in data.items()}
    out = {n: d.copy() for n, d in rows.items()}
    summary = {}
    shared = (
        None if exclude else fit([pairs[m] for m in sorted(data)], int(seed), linear)
    )
    for n, r in data.items():
        net = (
            shared
            if shared is not None
            else fit([pairs[m] for m in sorted(data) if n != m], int(seed), linear)
        )
        limit = calibrate(net, {n: r} if local else data, scales)

        def select(opts, network=net, scale=scales[n], cut=limit):
            return choose(score(network, [x for x, _, _ in opts], scale), cut)

        detected = available = 0
        for t, opts in r["synthetic"]:
            j = select(opts)
            available += any(8 * h >= t + p and h > 0 for _, h, p in opts)
            if j is not None:
                _, h, p = opts[j]
                detected += int(8 * h >= t + p and h > 0)
        summary[n] = (detected, available, len(r["synthetic"]))
        for k, (truth, opts) in r["test"].items():
            if rows[n][k][2]:
                continue
            j = select(opts)
            if j is not None:
                out[n][k] = [truth, *opts[j][1:]]
    return out, summary


def ceiling(rows, data, count=5):
    # Diagnostic upper bound using annotations only after proposals are fixed.
    for n, r in data.items():
        missed = [
            (t, opts)
            for k, (t, opts) in r["test"].items()
            if k.startswith("structural_anomalies/") and not rows[n][k][1]
        ]
        best = [
            max([200 * h / (t + p) for _, h, p in opts[:count]], default=0)
            for t, opts in missed
        ]
        yield (
            n,
            len(best),
            sum(v > 0 for v in best),
            sum(v >= 25 for v in best),
            sum(v >= 50 for v in best),
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        archive = {
            s: {n: read(folder / f"{n}{s}_sieve.xz") for n in COUNTS}
            for s in ("42", "7")
        }
    else:
        archive = read(ARCHIVE)
    for s, data in archive.items():
        rows = before(s)
        verify(rows, data)
        baseline = previous(rows, read(ORIGINAL)[s]["200"], 1.4, None)
        for count in (1, 5):
            for result in ceiling(baseline, data, count):
                print(s, count, *result, flush=True)
        for exclude, local in (
            (True, True),
            (False, True),
            (True, False),
            (False, False),
        ):
            for linear in (False, True):
                out, summary = replay(
                    rows, data, s, linear=linear, exclude=exclude, local=local
                )
                changed = [
                    (n[:3], k[0] + k[-3:], round(200 * h / (t + p), 1))
                    for n, d in out.items()
                    for k, (t, h, p) in d.items()
                    if not rows[n][k][2] and p
                ]
                print(
                    s,
                    exclude,
                    local,
                    linear,
                    summary,
                    np.sum(list(summary.values()), axis=0),
                    flush=True,
                )
                print(
                    [
                        v
                        for n, g, v in audit(out)
                        if n == "all" and g == "structural_anomalies"
                    ],
                    changed,
                    flush=True,
                )
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(archive, f, allow_nan=False)
