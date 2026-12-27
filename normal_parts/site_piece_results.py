"""Audit partial silhouettes and extra objects on the experimental pipeline."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_shell_results import apply as shell
from .site_shell_results import runs as prior


def runs():
    data = read("site_shell")
    return {s: (shell(d, data, s), a) for s, (d, a) in prior().items()}


def apply(rows, data, index=5, extra=True):
    if data.keys() != rows.keys():
        raise ValueError("Different products")
    out = {}
    for name, r in data.items():
        updated = rows[name].copy()
        if r is not None:
            if updated.keys() != r.keys():
                raise ValueError("Different photos")
            for k, record in r.items():
                if record and (extra or record[0] == "partial"):
                    updated[k] = [updated[k][0], *record[index]]
        out[name] = updated
    return out


if __name__ == "__main__":
    data = read("site_piece")
    for s, (old, _) in runs().items():
        for idx, extra in [(j, False) for j in range(1, 6)] + [(5, True)]:
            rows = apply(old, data, idx, extra)
            for n, g, (score, m, x, a, ok) in audit(rows):
                if (data.get(n) and (extra or g.startswith("s"))) or (
                    n == "all" and extra
                ):
                    print(s, idx, extra, n, g, round(score, 2), round(m, 2), x, a)
