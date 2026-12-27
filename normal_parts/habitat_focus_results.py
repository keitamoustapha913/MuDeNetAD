"""Replace the earlier compartment-specific route and compare calibration controls."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .five_product_audit import audit
from .flank_results import read
from .habitat import select_focus
from .hairline_results import current as before
from .rind_results import replay as replay_context

ARCHIVE = Path("normal_parts_habitat_focus.xz")


def replay(rows, data, mode="confirmed", factor=0.9, pad=1):
    for r in data.values():
        weights = np.asarray(r["weights"])
        sizes = np.asarray(r["sizes"])
        if (
            weights.ndim != 1
            or not 1 <= len(weights) <= 8
            or not np.isfinite(weights).all()
            or min(weights) < 0
            or weights.shape != sizes.shape
            or not np.issubdtype(sizes.dtype, np.integer)
            or min(sizes) < 1
        ):
            raise ValueError("Invalid normal regions")
    return replay_context(
        rows, data, rows.keys(), mode, factor, pad, selector=select_focus
    )


def current(seed):
    return replay(before(seed), read(ARCHIVE)[seed])


if __name__ == "__main__":
    records = {} if len(sys.argv) > 1 else read(ARCHIVE)
    for seed in ("42", "7"):
        base = before(seed)
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}_focus.xz") for n in base
            }
        for mode, factor, pad in (
            [
                (m, f, 1)
                for m in ("peak", "average", "mass", "confirmed")
                for f in (1, 1.5)
            ]
            + [("confirmed", f, 1) for f in (0.8, 0.9, 0.95)]
            + [("confirmed", 0.9, p) for p in (0, 2)]
        ):
            out = replay(base, records[seed], mode, factor, pad)
            changed = [
                (n, k, v)
                for n, d in out.items()
                for k, v in d.items()
                if base[n][k] != v
            ]
            for n, g, (score, mean, miss, alarms, ok) in audit(out):
                if n == "all" and g == "structural_anomalies":
                    print(
                        seed,
                        mode,
                        factor,
                        pad,
                        round(score, 3),
                        round(mean, 3),
                        miss,
                        alarms,
                        len(changed),
                        changed[:4],
                    )
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
