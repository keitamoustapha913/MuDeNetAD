"""Replay contour completion, preserving larger alarms and weakly supported gaps."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_endpoint_results import runs as prior
from .site_wrap import select
from .stable_outline import eligible


def apply(rows, data, method="dense"):
    if rows.keys() != data.keys():
        raise ValueError("Different collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in data.items():
        report = r["report"]
        if eligible(*r["stability"]) != (report is not None):
            raise ValueError("Inconsistent silhouette")
        if report is None:
            continue
        if rows[n].keys() != report["images"].keys():
            raise ValueError("Different photos")
        for k, (truth, opts) in report["images"].items():
            if truth != rows[n][k][0]:
                raise ValueError("Different annotations")
            key = select({j: v[1] for j, v in opts.items()}, rows[n][k][2], method)
            if key:
                result[n][k] = [truth, *opts[key]]
    return result


def runs():
    data = read("stable_outline")
    return {s: (apply(d, data[s]), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("stable_outline")
    for s, (d, _) in prior().items():
        for method in ("fixed", "global", "local", "wide", "rough", "all", "dense"):
            rows = apply(d, data[s], method)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if (n == "all" and method == "dense") or (
                    n != "all"
                    and data[s][n]["report"]
                    and (g.startswith("s") or method == "dense")
                ):
                    print(s, method, n, g, round(score, 3), round(m, 3), x, b)
            if method == "dense":
                print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
                for n, r in rows.items():
                    for k, v in r.items():
                        if v != d[n][k]:
                            print(k, d[n][k], v)
