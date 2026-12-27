"""Replay stationary end checks from measured mask areas."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_template_results import runs as prior
from .site_tip import select


def apply(rows, data, method="broad"):
    if rows.keys() != data.keys():
        raise ValueError("Different collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in data.items():
        if r is None:
            continue
        area, items = r
        if rows[n].keys() != items.keys():
            raise ValueError("Different photos")
        for k, rec in items.items():
            if rec is None:
                continue
            truth, _, size = rows[n][k]
            choice = select(
                {name: p for name, (_, p) in rec.items()}, size, area, method
            )
            if choice is not None:
                result[n][k] = (
                    [truth, 0, 0] if choice == "clear" else [truth, *rec[choice]]
                )
    return result


def runs():
    data = read("site_tip")
    return {s: (apply(d, data), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_tip")
    for s, (d, _) in prior().items():
        for method in ("blank", "clear", "broad"):
            rows = apply(d, data, method)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if method == "broad" or (data.get(n) and g == "structural_anomalies"):
                    print(s, method, n, g, round(score, 3), round(m, 3), x, b)
            print(
                s,
                method,
                sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)),
                "of 15",
            )
