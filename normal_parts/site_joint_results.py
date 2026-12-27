"""Recount connector inventory and body outlines from normal-only fits."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_joint import select
from .site_socket_results import runs as prior


def apply(rows, data, seed, index=5):
    if rows.keys() != data.keys():
        raise ValueError("Different collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in data.items():
        if r is None:
            continue
        if rows[n].keys() != r[seed].keys():
            raise ValueError("Different photos")
        for k, rec in r[seed].items():
            if rec is None:
                continue
            kind, *opts = rec
            truth, _, size = rows[n][k]
            j = select(kind, size, [area for _, area in opts], index)
            if j is not None:
                result[n][k] = [truth, *opts[j]]
    return result


def runs():
    data = read("site_joint")
    return {s: (apply(d, data, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_joint")
    for s, (d, _) in prior().items():
        for j in (0, 1, 4, 6, 7, 5):
            rows = apply(d, data, s, j)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if (data.get(n) and (g == "structural_anomalies" or j == 5)) or (
                    n == "all" and j == 5
                ):
                    print(s, j, n, g, round(score, 3), round(m, 3), x, b)
