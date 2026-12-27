"""Recount exchanged regional appearances on the experimental detector."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_exchange import pair
from .site_novel_results import runs as prior


def apply(rows, data, method="reciprocal"):
    if rows.keys() != data.keys():
        raise ValueError("Different collections")
    result = {}
    for n, r in data.items():
        updated = rows[n].copy()
        if r:
            if (
                len(r["keys"]) != len(updated)
                or set(r["keys"]) != updated.keys()
                or r["rows"].keys() != updated.keys()
            ):
                raise ValueError("Different photos")
            for key, a, b in zip(
                r["keys"], r["scores"]["42"], r["scores"]["7"], strict=True
            ):
                choice = pair([a, b], method)
                if choice:
                    i, j = choice
                    h, p = r["rows"][key][f"{i},{j}"]
                    if p > updated[key][2]:
                        updated[key] = [updated[key][0], h, p]
        result[n] = updated
    return result


def runs():
    data = read("site_exchange")
    return {s: (apply(d, data), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_exchange")
    for s, (d, _) in prior().items():
        for method in ("one_way", "both", "reciprocal"):
            for n, g, (score, m, x, a, ok) in audit(apply(d, data, method)):
                if n == "all" or data.get(n):
                    print(s, method, n, g, round(score, 2), round(m, 2), x, a)
