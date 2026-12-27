"""Recount paired length corrections on the mobile route."""

from .site_length import select
from .site_rim_results import audit, mobile, read
from .site_rim_results import runs as prior
from .verified_pair_results import validate


def apply(rows, seed, method="combined"):
    result = rows.copy()
    for n in mobile():
        dense = read("extent_dense")[n][seed]
        base = read("mobile_set")[n][seed]
        peak = read("peak_set_full")[n][1]
        extent = read("mobile_extent")[seed][n]
        pair = extent["images"]
        votes = read("site_length")[seed][n]
        threshold = max(v[0][2] for v in dense["validation"])
        if any(
            x.keys() != rows[n].keys()
            for x in (dense["details"], base, peak, pair, dense["methods"]["length"])
        ):
            raise ValueError("Different photographs")
        result[n] = rows[n].copy()
        for k, (truth, _, area) in rows[n].items():
            length = dense["methods"]["length"][k]
            if not length[2] or peak[k][1]["presence" + seed][2]:
                continue
            if (
                dense["details"][k][0][2] > threshold
                or area != length[2]
                or area != base[k][1][2]
            ):
                continue
            t, stats, opts = pair[k]
            validate(rows[n][k], t)
            validate(length, truth)
            aligned = [truth, *opts.get("aligned", [0, 0])]
            validate(aligned, truth)
            key = select(stats, aligned[2], votes[k], area, extent["evidence"], method)
            if key == "aligned":
                result[n][k] = aligned
            elif key == "clear":
                result[n][k] = [truth, 0, 0]
    return result


def runs():
    return {s: (apply(d, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    for s, (d, _) in prior().items():
        for method in ("project", "majority", "unanimous", "loose", "combined"):
            rows = apply(d, s, method)
            for n, g, (score, m, x, bad, ok) in audit(rows):
                if n in mobile() or n == "all" and method == "combined":
                    print(s, method, n, g, round(score, 3), round(m, 3), x, bad)
            for n in mobile():
                print([k for k, v in rows[n].items() if d[n][k][1] and not v[1]])
