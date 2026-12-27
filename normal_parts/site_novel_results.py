"""Recount local texture proposals, keeping annotation counts out of selection."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_bend_results import runs as prior
from .site_novel import select
from .site_route import candidate


def apply(rows, data, seed, method="spatial", index=3):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    out = {}
    routes = read("site_set") if method == "spatial" else None
    for name, (area, items) in data.items():
        updated = rows[name].copy()
        if updated.keys() != items.keys():
            raise ValueError("Different photos")
        if routes is not None:
            info = routes[name][0]
            if (
                candidate(
                    info["separation"], info.get("validation", 0), info.get("stable", 0)
                )
                != "spatial"
            ):
                out[name] = updated
                continue
        for key, opts in items.items():
            r = opts.get(seed)
            t, _, p = updated[key]
            if r and select(*r[:2], r[index][1], p, area, method):
                updated[key] = [t, *r[index]]
        out[name] = updated
    return out


def runs():
    data = read("site_novel")
    return {s: (apply(d, data, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_novel")
    for s, (old, _) in prior().items():
        for method in (
            "spatial",
            "blank",
            "either",
            "wide",
            "narrow",
            "all",
            "local",
            "shrink",
        ):
            for idx in (2, 3, 4):
                rows = apply(old, data, s, method, idx)
                print(
                    s,
                    method,
                    idx,
                    *[
                        (round(score, 2), round(m, 2), x, a)
                        for n, g, (score, m, x, a, ok) in audit(rows)
                        if n == "all" and g != "combined"
                    ],
                )
