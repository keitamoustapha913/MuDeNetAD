"""Audit additions to empty masks from neural texture-loss estimates."""

import numpy as np

from .site_cover import METHODS
from .site_wear_results import audit, read
from .site_wear_results import runs as prior
from .verified_pair_results import validate


def apply(rows, record, method="joint", factor=1.0):
    limits, photos = record
    if photos.keys() != rows.keys() or limits.keys() != set(METHODS) - {"joint"}:
        raise ValueError("Missing photos or calibration values")
    if method not in METHODS or not np.isfinite(factor) or factor < 1:
        raise ValueError("Invalid control")
    if not all(np.isfinite(v) and v >= 0 for v in limits.values()):
        raise ValueError("Invalid calibration")
    out = rows.copy()
    for k, (truth, opts) in photos.items():
        validate(rows[k], truth)
        for q, (ratio, h, p) in opts.items():
            validate([truth, h, p], truth)
            if q not in METHODS or not np.isfinite(ratio) or ratio <= 1:
                raise ValueError("Invalid texture response")
        if "joint" in opts and not all(
            j in opts and opts["joint"][0] <= opts[j][0] for j in ("detail", "relative")
        ):
            raise ValueError("Inconsistent shared peak")
        if not rows[k][2] and method in opts and opts[method][0] > factor:
            out[k] = [truth, *opts[method][1:]]
    return out


def runs(verbose=False):
    data = read("site_cover")
    result = {}
    material = read("site_outlier")
    if material.keys() != data.keys():
        raise ValueError("Missing material routing")
    for s, (d, a) in prior().items():
        if data.keys() != d.keys():
            raise ValueError("Different collections")
        new = {n: apply(d[n], r[s]) if material[n] else d[n] for n, r in data.items()}
        result[s] = (new, a)
        if verbose:
            for method in METHODS:
                obs = {n: apply(d[n], r[s], method) for n, r in data.items()}
                print(
                    s,
                    method,
                    [
                        (n, round(score, 3), round(m, 3), x, b)
                        for n, g, (score, m, x, b, ok) in audit(obs)
                        if g == "structural_anomalies"
                        and (n == "all" or obs[n] != d[n])
                    ],
                )
            for n in d:
                print(s, n, [(k, v) for k, v in new[n].items() if v != d[n][k]])
    return result


if __name__ == "__main__":
    for s, (d, _) in runs(True).items():
        print(s, sum(ok and n != "all" for n, g, (*_, ok) in audit(d)), "of 15")
