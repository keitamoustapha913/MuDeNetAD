"""Compare aligned print with independently tracked detail on all five products."""

from pathlib import Path

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .imprint_results import inspect
from .patch_balance_results import read as archive
from .site_print import select
from .site_wrap_results import runs as prior


def alignment(b, rows):
    scores = np.asarray(b["scores"])
    size = b["n"]
    if (
        set(b["keys"]) != rows.keys()
        or len(b["keys"]) != len(rows)
        or size < 2
        or scores.shape != (size + len(rows), 5)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid alignment records")
    return scores[:size], scores[size:]


def apply(rows, banks, records, mode="aligned"):
    if rows.keys() != banks.keys() or records.keys() != {
        n for n, b in banks.items() if b
    }:
        raise ValueError("Different eligible collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, versions in records.items():
        b = banks[n]
        r = versions["rotate"]
        inspect(r, rows[n])
        ref, queries = alignment(b, rows[n])
        for k, score in zip(b["keys"], queries, strict=True):
            t, ratios, h, p = r["images"][k]
            if select(ref, score, ratios, r["limits"], rows[n][k][2], p, mode):
                result[n][k] = [t, h, p]
    return result


def runs():
    banks = read("site_anchor")
    data = archive(Path("normal_parts_imprint_results.json.xz"))
    return {s: (apply(d, banks, data[s]), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    banks = read("site_anchor")
    data = archive(Path("normal_parts_imprint_results.json.xz"))
    for s, (d, _) in prior().items():
        for mode in ("empty", "reliable", "shrink", "raw", "aligned"):
            rows = apply(d, banks, data[s], mode)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if n in data[s] or (n == "all" and mode == "aligned"):
                    print(s, mode, n, g, round(score, 3), round(m, 3), x, b)
            if mode == "aligned":
                print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
                for n in data[s]:
                    for k, v in rows[n].items():
                        if v != d[n][k] and (k[0] != "s" or v[1] < d[n][k][1]):
                            print(k, d[n][k], v)
