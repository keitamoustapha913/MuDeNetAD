"""Recount aligned material profiles with independent level and color checks."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_gradient import select, stable
from .site_outlier_results import runs as prior


def apply(rows, data, fill, method="continuous"):
    if rows.keys() != data.keys() or rows.keys() != fill.keys():
        raise ValueError("Different collections")
    result = {}
    for n, r in data.items():
        updated = rows[n].copy()
        if r:
            info = fill[n]
            keys = info["keys"]
            if (
                len(keys) != len(updated)
                or set(keys) != updated.keys()
                or r["rows"].keys() != updated.keys()
            ):
                raise ValueError("Different photos")
            for k, v, ok in zip(keys, r["scores"], stable(info["scores"]), strict=True):
                j = select(v, ok, method)
                if j is not None:
                    updated[k] = [updated[k][0], *r["rows"][k][str(j)]]
        result[n] = updated
    return result


def runs():
    data = read("site_gradient")
    fill = read("site_fill")
    return {s: (apply(d, data, fill), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_gradient")
    fill = read("site_fill")
    for s, (d, _) in prior().items():
        for method in ("either", "split", "ends", "continuous"):
            for n, g, (score, m, x, a, ok) in audit(apply(d, data, fill, method)):
                if data.get(n) or (n == "all" and method == "continuous"):
                    print(s, method, n, g, round(score, 2), round(m, 2), x, a)
