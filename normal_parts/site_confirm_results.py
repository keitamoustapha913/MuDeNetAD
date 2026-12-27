"""Audit broad warning confirmation and regional shortage localization."""

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .site_confirm import action, confirmed
from .site_support_results import runs as prior


def inputs():
    return [read("site_" + m) for m in ("confirm", "presence", "outlier", "novel")]


def apply(rows, data, seed, method="joint"):
    if any(d.keys() != rows.keys() for d in data):
        raise ValueError("Different collections")
    evidence, presence, local, areas = data
    out = {}
    for n, r in evidence.items():
        updated = rows[n].copy()
        if r:
            p = presence[n]
            keys = r["keys"]
            if (
                len(keys) != len(updated)
                or set(keys) != updated.keys()
                or p["keys"] != keys
                or local[n][seed].keys() != updated.keys()
            ):
                raise ValueError("Different photos")
            scores = np.stack(
                [np.asarray(p["scores"][s])[p["n"] :, 1] for s in ("42", "7")], 1
            )
            for k, c, v in zip(keys, confirmed(r), scores, strict=True):
                t, _, size = updated[k]
                choice = action(
                    size,
                    min(r["sizes"]) * areas[n][0],
                    c,
                    local[n][seed][k][0],
                    v,
                    method,
                )
                if choice == "clear":
                    updated[k] = [t, 0, 0]
                elif choice == "replace":
                    updated[k] = [t, *p["images"][k][seed + "_1"]]
        out[n] = updated
    return out


def runs():
    data = inputs()
    return {s: (apply(d, data, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = inputs()
    for s, (d, _) in prior().items():
        for method in ("balance", "presence", "regional", "clear", "joint"):
            rows = apply(d, data, s, method)
            for n, g, (score, m, x, a, ok) in audit(rows):
                if data[0].get(n) or (n == "all" and method == "joint"):
                    print(s, method, n, g, round(score, 2), round(m, 2), x, a)
            if method == "joint":
                for n, r in rows.items():
                    for k, v in r.items():
                        if v != d[n][k]:
                            print(k, d[n][k], v)
