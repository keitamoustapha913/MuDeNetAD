"""Recount missing positions separately from inventory conflicts."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_orbit import accept
from .site_span_results import apply as span
from .site_span_results import current as prior


def current(seed):
    rows, areas = prior(seed)
    return span(rows, read("site_span"), seed), areas


def apply(rows, data, seed, method="agreement"):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    out = {}
    for name, old in rows.items():
        updated = old.copy()
        if data[name]:
            rec = data[name][seed]
            if rec["rows"].keys() != old.keys():
                raise ValueError("Different photos")
            for k, e in rec["rows"].items():
                if e is None or old[k][2] > 1.2 * rec["area"]:
                    continue
                if method == "agreement":
                    both = [data[name][s] for s in ("42", "7")]
                    actions = [(d["rows"][k] or ["ok"])[0] for d in both]
                    if not accept(
                        actions, [d["rate"] for d in both], old[k][2], rec["area"]
                    ):
                        continue
                if method == "count" and e[0] in ("type", "uniform"):
                    continue
                if method == "missing" and e[0] != "missing":
                    continue
                updated[k] = [old[k][0], *e[1:]]
        out[name] = updated
    return out


if __name__ == "__main__":
    data = read("site_orbit")
    for s in ("42", "7"):
        old = current(s)[0]
        for method in ("missing", "count", "all", "agreement"):
            rows = apply(old, data, s, method)
            for n, g, (score, m, x, a, ok) in audit(rows):
                if data.get(n) or (n == "all" and method == "agreement"):
                    print(s, method, n, g, round(score, 2), round(m, 2), x, a)
