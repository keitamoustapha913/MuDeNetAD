"""Measure the separate contributions of distance and occupancy."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_assort_results import apply as assort
from .site_assort_results import current as prior
from .site_span import decision


def current(seed):
    rows, areas = prior(seed)
    return assort(rows, read("site_assort")), areas


def apply(rows, data, seed, method="both"):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    out = {}
    for name, old in rows.items():
        updated = old.copy()
        if data[name]:
            r = data[name][seed]
            if r["photos"].keys() != old.keys():
                raise ValueError("Different photos")
            for k, e in r["photos"].items():
                action = decision(e[0] if e else None, r["limits"], method)
                t = old[k][0]
                if action == "scene":
                    # The whole frame contains every marked pixel.
                    updated[k] = [t, t, e[3]]
                elif action == "trace":
                    updated[k] = [t, e[4], e[5]]
                elif action == "span":
                    updated[k] = [t, e[1], e[2]]
        out[name] = updated
    return out


if __name__ == "__main__":
    data = read("site_span")
    for s in ("42", "7"):
        old = current(s)[0]
        for method in (None, "short", "full", "middle", "unverified", "both"):
            rows = apply(old, data, s, method) if method else old
            for n, g, (score, m, x, a, ok) in audit(rows):
                if data.get(n) or (n == "all" and method == "both"):
                    print(s, method, n, g, round(score, 2), round(m, 2), x, a)
