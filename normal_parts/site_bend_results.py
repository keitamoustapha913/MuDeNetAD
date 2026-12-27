"""Recount bent extensions without using annotations for alarm selection."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_tint_results import runs as prior


def apply(rows, data, seed, index=2, agree=False):
    if data.keys() != rows.keys():
        raise ValueError("Different products")
    out = {}
    for name, r in data.items():
        updated = rows[name].copy()
        if r:
            if updated.keys() != r["rows"].keys():
                raise ValueError("Different photos")
            for k, rec in r["rows"].items():
                keys = ("42", "7") if agree else (seed,)
                if all(
                    s in rec and s in r["limits"] and rec[s][0] > r["limits"][s]
                    for s in keys
                ):
                    updated[k] = [updated[k][0], *rec[seed][index]]
        out[name] = updated
    return out


def runs():
    data = read("site_bend")
    return {s: (apply(rows, data, s), areas) for s, (rows, areas) in prior().items()}


if __name__ == "__main__":
    data = read("site_bend")
    for s, (old, _) in prior().items():
        for agree in (False, True):
            for idx in (1, 2, 3):
                rows = apply(old, data, s, idx, agree)
                for n, g, (score, m, x, a, ok) in audit(rows):
                    if (data.get(n) and (g.startswith("s") or idx == 2)) or (
                        n == "all" and idx == 2
                    ):
                        print(s, agree, idx, n, g, round(score, 2), round(m, 2), x, a)
