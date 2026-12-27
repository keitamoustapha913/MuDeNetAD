"""Recount tear repairs using only model measurements for selection."""

from .site_contour_results import audit, read
from .site_contour_results import runs as prior
from .site_seam import supported
from .stable_outline import eligible
from .verified_pair_results import validate


def apply(rows, local, repair, counts, method="original"):
    if rows.keys() != local.keys() or rows.keys() != repair.keys():
        raise ValueError("Different image set")
    if counts.keys() != {k for k, (_, opts) in local.items() if "local" in opts}:
        raise ValueError("Incomplete gaps")
    result = rows.copy()
    for k, options in counts.items():
        truth, touched, opts = repair[k]
        validate(rows[k], truth)
        if local[k][0] != truth or options["original"] != opts["linear3"]:
            raise ValueError("Different gap model")
        for pair in options.values():
            validate([truth, *pair], truth)
        size = opts["linear3"][1]
        area = rows[k][2]
        gap = local[k][1]["local"][1]
        if method == "unrestricted":
            use = bool(area)
        else:
            use = supported(area, gap, touched and method != "similar", size)
        if use:
            key = "original" if method in ("similar", "unrestricted") else method
            result[k] = [truth, *options[key]]
    return result


def runs(verbose=False):
    data = read("site_seam")
    repairs = read("outline_repair")
    stable = read("stable_outline")
    out = {}
    for s, (d, a) in prior().items():
        names = {n for n, v in stable[s].items() if eligible(*v["stability"])}
        if names != data.keys() or names != repairs[s].keys():
            raise ValueError("Different silhouette collections")
        new = d.copy()
        for n in names:
            args = (
                d[n],
                stable[s][n]["report"]["images"],
                repairs[s][n]["images"],
                data[n][s],
            )
            new[n] = apply(*args)
            if verbose:
                for method in (
                    "similar",
                    "unrestricted",
                    "original",
                    "transpose",
                    "intersection",
                    "union",
                    "mean",
                ):
                    rows = apply(*args, method)
                    print(
                        s,
                        method,
                        [
                            (round(score, 4), round(m, 4), x, b)
                            for name, g, (score, m, x, b, ok) in audit({**d, n: rows})
                            if name == n
                        ],
                    )
                print("Changed", [k for k in d[n] if new[n][k] != d[n][k]])
        out[s] = (new, a)
    return out


if __name__ == "__main__":
    for s, (d, _) in runs(True).items():
        print(s, sum(ok and n != "all" for n, g, (*_, ok) in audit(d)), "of 15")
        for n, g, (score, m, x, b, ok) in audit(d):
            print(s, n, g, round(score, 4), round(m, 4), x, b)
