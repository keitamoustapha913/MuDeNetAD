"""Audit expansion estimates calibrated on normal colour examples."""

import numpy as np

from .site_pigment import RADII, choose
from .site_polish_results import audit, mobile, read
from .site_polish_results import runs as prior
from .verified_pair_results import validate


def apply(rows, records, reference, s, method="learned"):
    limits, photos = reference
    expected = {k for k, (_, o) in photos.items() if s in o and o[s][0][1] > limits[s]}
    if records.keys() != expected:
        raise ValueError("Incomplete colour proposals")
    out = rows.copy()
    for k, (truth, scores, opts) in records.items():
        validate(rows[k], truth)
        if (
            len(opts) != len(RADII)
            or len(scores) != len(opts)
            or not np.all((np.array(scores) >= 0) & (np.array(scores) <= 1))
        ):
            raise ValueError("Invalid estimates")
        for pair in opts:
            validate([truth, *pair], truth)
        if [opts[j] for j in (0, 2, 4)] != photos[k][1][s]:
            raise ValueError("Different colour masks")
        idx = choose(scores, [p for _, p in opts], limits[s], rows[k][2], method)
        if idx is not None:
            out[k] = [truth, *opts[idx]]
    return out


def runs():
    data = read("site_pigment")
    if data.keys() != mobile():
        raise ValueError("Different mobile collections")
    ref = read("colour_support")
    return {
        s: ({**d, **{n: apply(d[n], r[s], ref[n], s) for n, r in data.items()}}, a)
        for s, (d, a) in prior().items()
    }


if __name__ == "__main__":
    data = read("site_pigment")
    ref = read("colour_support")
    for s, (d, a) in prior().items():
        for n in mobile():
            for method in ("raw", "fixed", "unconditional", "bounded", "learned"):
                rows = apply(d[n], data[n][s], ref[n], s, method)
                print(
                    s,
                    method,
                    [
                        (round(score, 3), round(m, 3), x, b)
                        for name, g, (score, m, x, b, ok) in audit({**d, n: rows})
                        if name == n
                    ],
                )
                if method == "learned":
                    for k, v in rows.items():
                        if v != d[n][k]:
                            print(k[-3:], d[n][k], v)
