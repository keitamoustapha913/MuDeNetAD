"""Measure how agreement between normal color models affects localization."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_arc_results import runs as prior
from .site_stain import accept


def apply(rows, data, threshold=0.75):
    if rows.keys() != data.keys():
        raise ValueError("Different collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in data.items():
        if r is None:
            continue
        area, items = r
        if rows[n].keys() != items.keys():
            raise ValueError("Different photos")
        for k, (hit, size, core, common) in items.items():
            t, _, p = rows[n][k]
            if accept(p, area, size, core, common, threshold):
                result[n][k] = [t, hit, size]
    return result


def runs():
    data = read("site_stain")
    return {s: (apply(d, data), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_stain")
    for s, (d, _) in prior().items():
        for threshold in (0, 0.5, 0.75, 0.9):
            rows = apply(d, data, threshold)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if (data.get(n) and (threshold == 0.75 or g.startswith("s"))) or (
                    n == "all" and threshold == 0.75
                ):
                    print(s, threshold, n, g, round(score, 3), round(m, 3), x, b)
            if threshold == 0.75:
                print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
                for n, r in rows.items():
                    for k, v in r.items():
                        if v != d[n][k]:
                            print(k, d[n][k], v)
