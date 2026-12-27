"""Measure compact extra material after changing the support threshold."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_border import DEFAULT, SETTINGS
from .site_stain_results import runs as prior


def apply(rows, data, index=DEFAULT):
    if rows.keys() != data.keys():
        raise ValueError("Different collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in data.items():
        if r is None:
            continue
        if rows[n].keys() != r.keys():
            raise ValueError("Different photos")
        for k, opts in r.items():
            if opts is not None:
                result[n][k] = [rows[n][k][0], *opts[index]]
    return result


def runs():
    data = read("site_border")
    return {s: (apply(d, data), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_border")
    for s, (d, _) in prior().items():
        for i in range(len(SETTINGS)):
            rows = apply(d, data, i)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if (data.get(n) and g.startswith("s")) or (
                    i == DEFAULT and (n == "all" or data.get(n))
                ):
                    print(s, SETTINGS[i], n, g, round(score, 4), round(m, 3), x, b)
            print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
