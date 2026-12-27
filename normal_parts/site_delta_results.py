"""Measure recovery of previously empty detections from local color contrast."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_delta import accept
from .site_shade_results import runs as prior


def apply(rows, data, method="familiar", scale=2, index=1):
    if rows.keys() != data.keys():
        raise ValueError("Different collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in result.items():
        if r.keys() != data[n].keys():
            raise ValueError("Different photos")
        for k, (truth, _, size) in r.items():
            value = data[n][k][scale]
            if not size and value and accept(value[0], value[-1], method):
                r[k] = [truth, *value[index]]
    return result


def runs():
    data = read("site_delta")
    return {s: (apply(d, data), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("site_delta")
    for s, (d, _) in prior().items():
        for method, scale in [
            ("raw", 0),
            ("raw", 1),
            ("raw", 2),
            ("median", 2),
            ("max", 2),
            ("quiet", 2),
            ("familiar", 0),
            ("familiar", 1),
            ("familiar", 2),
        ]:
            rows = apply(d, data, method, scale)
            for n, g, (score, m, x, a, ok) in audit(rows):
                if n == "all" or (
                    method == "familiar" and scale == 2 and g == "structural_anomalies"
                ):
                    print(s, method, scale, n, g, round(score, 3), round(m, 3), x, a)
