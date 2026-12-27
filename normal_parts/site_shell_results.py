"""Audit enlarged component detection after the shared surface checks."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_residue_results import current as prior
from .site_residue_results import resolve


def runs():
    old = {s: prior(s) for s in ("42", "7")}
    data = read("site_residue")
    return {
        s: (resolve(old[s][0], old[o][0], data, s), old[s][1])
        for s, o in (("42", "7"), ("7", "42"))
    }


def apply(rows, data, method, index=7):
    if data.keys() != rows.keys():
        raise ValueError("Different products")
    out = {}
    for name, r in data.items():
        updated = rows[name].copy()
        if r:
            if updated.keys() != r["rows"].keys():
                raise ValueError("Different photos")
            for k, record in r["rows"].items():
                if method in record:
                    updated[k] = [updated[k][0], *record[method][index]]
        out[name] = updated
    return out


if __name__ == "__main__":
    data = read("site_shell")
    for s, (old, _) in runs().items():
        for method in (None, "vote", s):
            for idx in [5] if not method else range(3, 8):
                rows = apply(old, data, method, idx)
                for n, g, (score, m, x, a, ok) in audit(rows):
                    if data.get(n) or (n == "all" and method == s and idx == 7):
                        print(s, method, idx, n, g, round(score, 2), round(m, 2), x, a)
