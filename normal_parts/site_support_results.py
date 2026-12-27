"""Recount connector support changes across the five products."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_gradient_results import runs as prior
from .site_support import select


def apply(rows, data, seed, method="guarded"):
    if rows.keys() != data.keys():
        raise ValueError("Different collections")
    result = {}
    for n, r in data.items():
        updated = rows[n].copy()
        if r:
            limit, items, maximum = r[seed]
            if updated.keys() != items.keys():
                raise ValueError("Different photos")
            for k, rec in items.items():
                if rec is None:
                    continue
                idx = select(rec[0], limit, rec[2], rec[5], maximum, method)
                if idx is not None:
                    updated[k] = [updated[k][0], *rec[3 + idx]]
        result[n] = updated
    return result


def runs():
    data = read("site_support")
    return {s: (apply(d, data, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_support")
    for s, (d, _) in prior().items():
        for method in ("whole", "local", "adaptive", "guarded"):
            for n, g, (score, m, x, a, ok) in audit(apply(d, data, s, method)):
                if data.get(n) or (n == "all" and method == "guarded"):
                    print(s, method, n, g, round(score, 2), round(m, 2), x, a)
