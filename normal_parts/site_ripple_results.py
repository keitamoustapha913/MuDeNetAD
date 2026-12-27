"""Recount neural texture proposals on the mobile route."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_delta_results import runs as prior
from .site_ripple import select


def apply(rows, data, method="scale", index=5):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    out = {n: r.copy() for n, r in rows.items()}
    for n, r in data.items():
        if r is None:
            continue
        if r.keys() != rows[n].keys():
            raise ValueError("Different photos")
        for k, (_, scores, *options) in r.items():
            t, _, size = rows[n][k]
            if max(scores) <= 1:
                continue
            hit, area = options[index]
            if select(scores, size, area, method):
                out[n][k] = [t, hit, area]
    return out


def runs():
    data = read("site_ripple")
    return {s: (apply(d, data), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_ripple")
    for s, (d, _) in prior().items():
        for method in (
            "peak",
            "broad",
            "blank",
            "replace",
            "unbuffered",
            "strict",
            "scale",
        ):
            rows = apply(d, data, method)
            for n, g, (f, m, x, b, ok) in audit(rows):
                if (
                    data.get(n) and (method == "scale" or g == "structural_anomalies")
                ) or (n == "all" and method == "scale"):
                    print(s, method, n, g, round(f, 3), round(m, 3), x, b)
            if method == "scale":
                for n, r in rows.items():
                    for k, v in r.items():
                        if v != d[n][k]:
                            print(k, d[n][k], v)
