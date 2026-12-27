"""Audit color-conditioned texture alarms on previously empty predictions."""

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .rare_confirm_results import current as before


def supported(score, peak, support):
    return score > peak and support >= 13**2


def current(seed):
    return apply(before(seed), seed, "supported")


def apply(prior, seed, method="peak", outline=2):
    raw = read("finish_texture")
    areas = read("finish_area")
    idx = ("42", "7").index(seed)
    result = {}
    for name, rows in prior.items():
        updated = rows.copy()
        train = np.asarray(areas[name]["held"])[:, idx]
        size, peak = train.max(0)
        margin = train[:, 1].std()
        for key, base in rows.items():
            if base[2]:
                continue
            area, score, options, support = areas[name]["test"][key][idx]
            original = raw[name]["test"][key]
            if any(row[0] != base[0] for row in options):
                raise ValueError("Different annotation counts")
            if method in ("raw", "plain"):
                updated[key] = original[0 if method == "plain" else idx + 1][1]
            elif (
                area
                and {
                    "supported": supported(score, peak, support),
                    "size": area > size,
                    "peak": score > peak,
                    "margin": score > peak + margin,
                    "both": score > peak and area > size,
                }[method]
            ):
                updated[key] = options[outline]
        result[name] = updated
    return result


if __name__ == "__main__":
    for s in ("42", "7"):
        old = before(s)
        for method in ("plain", "raw", "size", "peak", "margin", "both", "supported"):
            new = apply(old, s, method)
            print(
                s,
                method,
                next(
                    v
                    for n, g, v in audit(new)
                    if n == "all" and g == "structural_anomalies"
                ),
            )
            if method not in ("plain", "raw"):
                print(
                    [
                        (n, k, v)
                        for n, d in new.items()
                        for k, v in d.items()
                        if old[n][k] != v
                    ]
                )
