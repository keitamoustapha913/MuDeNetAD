"""Audit predicted positions against earlier experimental masks."""

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .site_anchor import decisions
from .site_balance_results import current as prior
from .site_balance_results import single_group
from .site_fine_results import summarize


def current(seed):
    old, areas = prior(seed)
    return single_group(old, read("site_balance"), read("site_hide")), areas


def apply(old, data, mode="union", factor=2.0, quantile=0.05):
    if old.keys() != data.keys():
        raise ValueError("Different products")
    out = {}
    for name, r in data.items():
        updated = old[name].copy()
        if r:
            keys = r["keys"]
            if (
                len(keys) != len(updated)
                or set(keys) != updated.keys()
                or r["images"].keys() != updated.keys()
            ):
                raise ValueError("Different photos")
            flags = decisions(
                np.asarray(r["scores"]),
                r["n"],
                [updated[k][2] > 0 for k in keys],
                factor,
                quantile,
            )
            for k, flag in zip(keys, flags, strict=True):
                if flag:
                    updated[k] = [updated[k][0], *r["images"][k][mode]]
        out[name] = updated
    return out


if __name__ == "__main__":
    data = read("site_anchor")
    for s in ("42", "7"):
        old, _ = current(s)
        print(s, "prior", summarize(old))
        for mode in ("raw", "expected", "union"):
            for q in (0.0, 0.05):
                rows = apply(old, data, mode, quantile=q)
                print(s, mode, q, summarize(rows))
                for n, g, (score, m, miss, alarm, _) in audit(rows):
                    if data.get(n):
                        print(n, g[:1], round(score, 2), round(m, 2), miss, alarm)
