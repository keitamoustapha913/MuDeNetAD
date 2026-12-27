"""Audit shared context independently, in place of the compartment model, and after it."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .five_product_audit import audit
from .flank_results import read, validate
from .rind_results import ARCHIVE as COMPARTMENT
from .rind_results import eligible
from .rind_results import previous as before
from .rind_results import replay as add_compartment

ARCHIVE = Path("normal_parts_habitat.xz")


def replay(rows, data, mode="local", factor=1.5, pad=1, *, alone=False):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    if factor < 1 or not np.isfinite(factor):
        raise ValueError("Below stored proposal limit")
    idx = ("global", "local").index(mode)
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        limits = np.asarray(r["limits"])
        sizes = np.asarray(r["sizes"])
        if (
            limits.ndim != 1
            or not 1 <= len(limits) <= 8
            or not np.isfinite(limits).all()
            or min(limits) < 0
            or limits.shape != sizes.shape
            or not np.issubdtype(sizes.dtype, np.integer)
            or min(sizes) < 1
        ):
            raise ValueError("Invalid normal regions")
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different photos")
        for k, (truth, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if len(opts) != 2:
                raise ValueError("Missing comparison")
            for score, counts in opts:
                if (
                    not np.isfinite(score)
                    or score < 0
                    or len(counts) != (3 if score > 1 else 0)
                ):
                    raise ValueError("Invalid proposal")
                for pair in counts:
                    if len(pair) != 2:
                        raise ValueError("Invalid counts")
                    validate([truth, *pair], truth)
            if alone or not old[2]:
                score, counts = opts[idx]
                out[n][k] = [truth, *counts[pad]] if score > factor else [truth, 0, 0]
    return out


if __name__ == "__main__":
    records = {} if len(sys.argv) > 1 else read(ARCHIVE)
    for seed in ("42", "7"):
        base = before(seed)
        prior = add_compartment(base, read(COMPARTMENT)[seed]["16"], eligible(seed))
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}_shared.xz") for n in prior
            }
        for mode in ("global", "local"):
            for factor in (1, 1.25, 1.5, 2):
                for kind, old in [
                    ("alone", base),
                    ("replace", base),
                    ("extend", prior),
                ]:
                    out = replay(
                        old, records[seed], mode, factor, alone=kind == "alone"
                    )
                    changed = [
                        (n, k, v)
                        for n, d in out.items()
                        for k, v in d.items()
                        if old[n][k] != v
                    ]
                    for n, g, (score, mean, miss, alarms, ok) in audit(out):
                        if n == "all" and g == "structural_anomalies":
                            print(
                                seed,
                                mode,
                                factor,
                                kind,
                                round(score, 3),
                                round(mean, 3),
                                miss,
                                alarms,
                                len(changed),
                                changed[:3] if kind != "alone" else "",
                            )
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
