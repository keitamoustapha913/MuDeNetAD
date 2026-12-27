"""Audit aligned local, slot and whole-support predictions."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_joint_results import runs as prior
from .site_template import select


def apply(rows, data, seed, method="full"):
    if rows.keys() != data.keys():
        raise ValueError("Different collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in data.items():
        if r is None:
            continue
        area, items = r[seed]
        if rows[n].keys() != items.keys():
            raise ValueError("Different photos")
        for k, rec in items.items():
            if rec is None:
                continue
            scores, *opts = rec
            truth, _, size = rows[n][k]
            j = select(scores, size, area, method)
            if j is not None and opts[j][1]:
                result[n][k] = [truth, *opts[j]]
    return result


def runs():
    data = read("site_template")
    return {s: (apply(d, data, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_template")
    for s, (d, _) in prior().items():
        for method in (
            "slot",
            "local",
            "narrow",
            "rectangle",
            "loose",
            "tight",
            "unprotected",
            "compact",
            "full",
        ):
            rows = apply(d, data, s, method)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if (
                    data.get(n) and (g == "structural_anomalies" or method == "full")
                ) or (n == "all" and method == "full"):
                    print(s, method, n, g, round(score, 3), round(m, 3), x, b)
            if method == "full":
                print(
                    s, sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15"
                )
                for n, r in rows.items():
                    for k, v in r.items():
                        if v != d[n][k] and (k[0] != "s" or not d[n][k][1]):
                            print(k, d[n][k], v)
