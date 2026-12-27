"""Replay checks for unreported damage without overriding other warnings."""

import numpy as np

from .blemish import choose, limits_from
from .hairline_results import replay
from .site_bruise_results import audit, read, validate
from .site_bruise_results import runs as prior


def recover(rows, record):
    if rows.keys() != record["images"].keys():
        raise ValueError("Different photographs")
    limits = limits_from(record["cal"])
    out = rows.copy()
    for k, (truth, scores, opts) in record["images"].items():
        validate(rows[k], truth)
        if len(scores) != 12 or not np.isfinite(scores).all() or limits.shape != (12,):
            raise ValueError("Invalid surface scores")
        if bool((scores[:6] > limits[:6]).any()) != ("combined" in opts):
            raise ValueError("Missing or unexpected combined proposal")
        if "combined" in opts:
            hit, size = opts["combined"]
            validate([truth, hit, size], truth)
            if choose({"combined": size}, rows[k][2], set(), "empty"):
                out[k] = [truth, hit, size]
    return out


def runs(verbose=False):
    lines = read("hairline")
    surfaces = read("blemish")
    material = {n for n, r in read("site_outlier").items() if r}
    result = {}
    for s, (d, a) in prior().items():
        if surfaces[s].keys() != material:
            raise ValueError("Different material route")
        mid = replay(d, lines[s])
        new = mid.copy()
        for name in material:
            new[name] = recover(mid[name], surfaces[s][name])
        result[s] = (new, a)
        if verbose:
            for label, rows in (("before", d), ("shadow", mid), ("both", new)):
                print(
                    s,
                    label,
                    [
                        (n, g, round(score, 4), round(m, 4), x, b)
                        for n, g, (score, m, x, b, ok) in audit(rows)
                        if n in material or n == "all"
                    ],
                )
            print(
                s,
                [
                    (n, k, v)
                    for n, r in new.items()
                    for k, v in r.items()
                    if v != d[n][k]
                ],
            )
    return result


if __name__ == "__main__":
    for s, (d, _) in runs(True).items():
        print(s, sum(ok and n != "all" for n, g, (*_, ok) in audit(d)), "of 15")
