"""Check held-out inventory and local shape predictions on both runs."""

import numpy as np

from .site_fragment_results import audit, mobile, read
from .site_fragment_results import runs as prior
from .site_rim import select
from .verified_pair_results import validate


def apply(rows, eligible, damage, shapes, method="combined"):
    if (
        damage.keys() != eligible
        or shapes.keys() != eligible
        or not eligible <= rows.keys()
    ):
        raise ValueError("Different mobile collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n in eligible:
        a, b = damage[n], shapes[n]
        if a["images"].keys() != rows[n].keys() or b["images"].keys() != rows[n].keys():
            raise ValueError("Different photographs")
        if not np.isfinite(a["area"]) or a["area"] <= 0:
            raise ValueError("Invalid normal area")
        for k, (truth, scores, opts) in a["images"].items():
            validate(rows[n][k], truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            counts, names = b["images"][k]
            validate(counts, truth)
            if set(names) - {"bend", "interior"} or (counts[2] and not names):
                raise ValueError("Invalid shape proposals")
            area = rows[n][k][2]
            key = select(scores, opts, a["area"], area, method)
            if key in opts and opts[key][1]:
                result[n][k] = [truth, *opts[key]]
            elif not area and method in ("combined", "shape", "blank") and counts[2]:
                result[n][k] = counts
    return result


def runs():
    a, b = read("motif_damage"), read("site_rim")
    return {
        s: (apply(d, mobile(), a[s], b[s]), areas) for s, (d, areas) in prior().items()
    }


if __name__ == "__main__":
    a, b = read("motif_damage"), read("site_rim")
    for s, (d, _) in prior().items():
        for method in (
            "neural",
            "guarded",
            "extra",
            "shape",
            "blank",
            "full",
            "combined",
        ):
            rows = apply(d, mobile(), a[s], b[s], method)
            for n, g, (score, m, x, bad, ok) in audit(rows):
                if (n in a[s] and (g[0] != "c" or method == "combined")) or (
                    n == "all" and method == "combined"
                ):
                    print(s, method, n, g, round(score, 4), round(m, 4), x, bad)
            if method == "combined":
                print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
                for n in a[s]:
                    for k, v in rows[n].items():
                        if v != d[n][k] and k[0] != "l":
                            print(k, d[n][k], v)
