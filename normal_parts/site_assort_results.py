"""Replay learned and raw diversity controls with identical regions."""

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .site_assort import choose
from .site_fill_results import apply as fill
from .site_fill_results import current as prior


def current(seed):
    old, areas = prior(seed)
    return fill(old, read("site_fill"), read("site_anchor"), seed), areas


def apply(old, data, raw=False, column=0, cut=2):
    if old.keys() != data.keys():
        raise ValueError("Different products")
    out = {}
    for name, r in data.items():
        updated = old[name].copy()
        if r and r["scores"]:
            keys = r["keys"]
            if (
                len(keys) != len(updated)
                or set(keys) != updated.keys()
                or r["images"].keys() != updated.keys()
            ):
                raise ValueError("Different photos")
            scores = np.stack(
                [a["raw"] if raw else np.minimum(a["42"], a["7"]) for a in r["scores"]],
                1,
            )
            for k, v in zip(keys, scores[:, :, column], strict=True):
                regions = r["images"][k]
                j = choose(
                    v, [regions[str(i)][1] for i in range(len(v))], updated[k][2], cut
                )
                if j is not None:
                    updated[k] = [updated[k][0], *regions[str(j)]]
        out[name] = updated
    return out


if __name__ == "__main__":
    data = read("site_assort")
    for s in ("42", "7"):
        old = current(s)[0]
        for label, rows in [
            ("before", old),
            ("raw", apply(old, data, True)),
            ("smooth", apply(old, data, column=1)),
            ("learned", apply(old, data)),
        ]:
            for n, g, (score, m, x, a, ok) in audit(rows):
                if n == "all" or data.get(n):
                    print(s, label, n, g, round(score, 2), round(m, 2), x, a)
