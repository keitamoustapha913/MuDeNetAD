"""Audit filled material areas and mismatch warnings from the learned boundary."""

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .site_anchor_results import apply as anchor
from .site_anchor_results import current as prior
from .site_fill import conflicts, decide
from .site_fine_results import summarize


def current(seed):
    old, areas = prior(seed)
    return anchor(old, read("site_anchor")), areas


def apply(old, data, anchors, seed, index=4, variant=True, guard=True):
    if old.keys() != data.keys() or data.keys() != anchors.keys():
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
            a = anchors[name]
            changes = False
            if variant and a:
                if a["keys"] != keys:
                    raise ValueError("Different detail photos")
                changes = conflicts(np.asarray(a["scores"]), a["n"])
            flags = decide(r["scores"], changes, guard)
            for k, flag in zip(keys, flags, strict=True):
                h, p = r["images"][k][seed + "_" + str(index)]
                if flag and p:
                    updated[k] = [updated[k][0], h, p]
        out[name] = updated
    return out


if __name__ == "__main__":
    data = read("site_fill")
    anchors = read("site_anchor")
    for s in ("42", "7"):
        old, _ = current(s)
        print(s, "prior", summarize(old))
        for index, variant, guard in [
            (0, False, True),
            (1, False, True),
            (2, False, True),
            (3, False, True),
            (3, True, False),
            (3, True, True),
            (4, True, True),
        ]:
            rows = apply(old, data, anchors, s, index, variant, guard)
            print(s, index, variant, guard, summarize(rows))
            for n, g, (score, m, miss, alarm, _) in audit(rows):
                if data.get(n):
                    print(n, g[:1], round(score, 2), round(m, 2), miss, alarm)
