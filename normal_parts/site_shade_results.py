"""Replay material and patch scale decisions without fitting on defect labels."""

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .site_confirm_results import runs as prior
from .site_shade import STARTS, decide, guards, movement


def inputs():
    return [read("site_" + m) for m in ("outlier", "exchange", "balance", "novel")]


def apply(rows, data, seed, method="joint"):
    local, exchange, balance, areas = data
    if any(d.keys() != rows.keys() for d in data):
        raise ValueError("Different collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in local.items():
        if not r:
            continue
        x = exchange[n]
        keys = x["keys"]
        if (
            keys != balance[n]["keys"]
            or len(keys) != len(rows[n])
            or set(keys) != rows[n].keys()
            or any(r[s].keys() != rows[n].keys() for s in STARTS)
        ):
            raise ValueError("Different photos")
        peaks = np.array([[r[s][k][0] for s in STARTS] for k in keys])
        active, _ = guards(balance[n]["records"], x["scores"], peaks.max(1))
        for i, (k, p, a) in enumerate(zip(keys, peaks, active, strict=True)):
            (u, v), strong, reverse = movement([x["scores"][s][i] for s in STARTS])
            pair = x["rows"][k][f"{u},{v}"]
            t, _, size = rows[n][k]
            choice = decide(
                size,
                areas[n][0],
                p,
                [r[s][k][1][1] for s in STARTS],
                a,
                strong,
                reverse,
                pair[1],
                method,
            )
            if choice == "pair":
                result[n][k] = [t, *pair]
            elif choice == "patch":
                result[n][k] = [t, *r[seed][k][1]]
            elif choice == "core":
                result[n][k] = [t, *r[STARTS[p.argmax()]][k][3]]
    return result


def runs():
    data = inputs()
    return {s: (apply(d, data, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = inputs()
    for s, (d, _) in prior().items():
        for method in ("unguarded", "expand", "shrink", "joint"):
            rows = apply(d, data, s, method)
            for n, g, (score, m, x, a, ok) in audit(rows):
                if data[0].get(n) or (n == "all" and method == "joint"):
                    print(s, method, n, g, round(score, 2), round(m, 2), x, a)
            if method == "joint":
                for n, r in rows.items():
                    for k, v in r.items():
                        if v != d[n][k]:
                            print(k, d[n][k], v)
