"""Replay paired profile and feature-distance checks with fixed earlier predictions."""

from .mobile_copy import limits_from
from .site_metal import select
from .site_unexplained_results import audit, mobile, read
from .site_unexplained_results import runs as prior


def apply(rows, eligible, profiles, copies, method="combined"):
    if not profiles.keys() == copies.keys() == eligible or not eligible <= rows.keys():
        raise ValueError("Different mobile collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n in eligible:
        a, b = profiles[n]["images"], copies[n]["images"]
        if not a.keys() == b.keys() == rows[n].keys():
            raise ValueError("Different photos")
        limits = limits_from(copies[n]["cal"])
        for k, (truth, agreement, opts) in b.items():
            if truth != rows[n][k][0] or truth != a[k][0]:
                raise ValueError("Different annotations")
            bright = a[k][2].get("minimum")
            action = select(
                rows[n][k][2],
                bright[1][1] if bright else 0,
                agreement,
                {j: v[0] for j, v in opts.items()},
                limits,
                opts["1"][1][1],
                method,
            )
            if action is None:
                continue
            if action == "profile":
                pair = bright[1]
            elif action == "strong":
                pair = opts["2"][3]
            else:
                pair = opts["1"][1]
            result[n][k] = [truth, *pair]
    return result


def runs():
    a, b = read("mobile_glare"), read("mobile_copy")
    eligible = mobile()
    return {
        s: (apply(d, eligible, a[s], b[s]), areas) for s, (d, areas) in prior().items()
    }


if __name__ == "__main__":
    a, b = read("mobile_glare"), read("mobile_copy")
    eligible = mobile()
    for s, (d, _) in prior().items():
        for method in ("unconfirmed", "profile", "strong", "texture", "combined"):
            rows = apply(d, eligible, a[s], b[s], method)
            for n, g, (score, m, x, bad, ok) in audit(rows):
                if n in eligible or (n == "all" and method == "combined"):
                    print(s, method, n, g, round(score, 3), round(m, 3), x, bad)
            if method == "combined":
                print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
