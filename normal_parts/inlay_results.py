"""Audit support outlines with and without a search over rotations."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .fissure_results import current as previous
from .flank_results import read, validate
from .inlay import MODES, choose
from .recount_results import report

ARCHIVE = Path("normal_parts_inlay.xz")


def eligible(seed):
    return {
        n
        for n, d in read(Path("normal_parts_bridge.xz"))[seed].items()
        if d is not None
    }


def replay(rows, data, expected, mode="both", margin=0.25, pad=1):
    if data.keys() != expected:
        raise ValueError("Different paired support collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different photo coverage")
        limits = r["limits"]
        if (
            len(limits) != len(MODES)
            or not np.isfinite(limits).all()
            or min(limits) < 0
        ):
            raise ValueError("Invalid normal calibration")
        for k, (truth, values, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if (
                len(values) != len(MODES)
                or not np.isfinite(values).all()
                or min(values) < 0
            ):
                raise ValueError("Invalid proposal scores")
            if opts.keys() != {m for m, x in zip(MODES, values, strict=True) if x > 0}:
                raise ValueError("Missing or unexpected proposal")
            for proposals in opts.values():
                if len(proposals) != 3:
                    raise ValueError("Different boundary comparisons")
                for pair in proposals:
                    validate([truth, *pair], truth)
            key = choose(values, limits, mode, margin)
            if key and not old[2]:
                out[n][k] = [truth, *opts[key][pad]]
    return out


def current(seed):
    return replay(previous(seed), read(ARCHIVE)[seed]["search"], eligible(seed))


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
                for kind in ("local", "search")
            }
        for kind in ("local", "search"):
            for mode, margin, pad in [(m, 0.25, 1) for m in MODES] + [
                ("both", 0, 1),
                ("both", 0.25, 1),
                ("both", 0.25, 2),
                ("both", 0.25, 0),
            ]:
                report(
                    seed,
                    rows,
                    replay(rows, records[seed][kind], products, mode, margin, pad),
                    f"{kind}_{mode}_{margin}_{pad}",
                )
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
