"""Audit support geometry checks using saved decisions and pixel counts."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_ripple_results import runs as prior
from .site_socket import choose


def apply(rows, data, seed, method="full"):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    out = {n: r.copy() for n, r in rows.items()}
    for n, r in data.items():
        if r is None:
            continue
        area, items = r[seed]
        if rows[n].keys() != items.keys():
            raise ValueError("Different photos")
        for k, (kind, verified, h, p) in items.items():
            t, _, size = rows[n][k]
            if choose(kind, verified, size, area, method):
                out[n][k] = [t, h, p]
    return out


def runs():
    data = read("site_socket")
    return {s: (apply(d, data, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_socket")
    for s, (d, _) in prior().items():
        for method in ("raw", "sizes", "verified", "full"):
            rows = apply(d, data, s, method)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if data.get(n) or (n == "all" and method == "full"):
                    print(s, method, n, g, round(score, 3), round(m, 3), x, b)
            if method == "full":
                for n, r in rows.items():
                    for k, v in r.items():
                        if v != d[n][k] and (k[0] != "l" or v[1] == 0):
                            print(k, d[n][k], v)
