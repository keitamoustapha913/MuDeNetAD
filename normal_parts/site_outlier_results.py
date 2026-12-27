"""Recount guarded regional patch predictions."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_exchange_results import runs as prior
from .site_outlier import guards, select


def apply(rows, data, seed, method="guarded", index=3):
    local, exchange, balance, areas = data
    if any(d.keys() != rows.keys() for d in data):
        raise ValueError("Different collections")
    result = {}
    for n, r in local.items():
        updated = rows[n].copy()
        if r:
            keys = exchange[n]["keys"]
            if (
                keys != balance[n]["keys"]
                or len(keys) != len(updated)
                or set(keys) != updated.keys()
                or r[seed].keys() != updated.keys()
            ):
                raise ValueError("Different photos")
            peaks = [r[seed][k][0] for k in keys]
            active, transfer = guards(
                balance[n]["records"], exchange[n]["scores"], peaks
            )
            for k, a, b in zip(keys, active, transfer, strict=True):
                z = r[seed][k]
                t, _, p = updated[k]
                if select(z[0], z[1][1], p, areas[n][0], a, b, method):
                    updated[k] = [t, *z[index]]
        result[n] = updated
    return result


def inputs():
    return tuple(read("site_" + m) for m in ("outlier", "exchange", "balance", "novel"))


def runs():
    data = inputs()
    return {s: (apply(d, data, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = inputs()
    for s, (d, _) in prior().items():
        for method in ("blank", "replace", "compact", "guarded"):
            for n, g, (score, m, x, a, ok) in audit(apply(d, data, s, method)):
                if data[0].get(n) or (n == "all" and method == "guarded"):
                    print(s, method, n, g, round(score, 2), round(m, 2), x, a)
