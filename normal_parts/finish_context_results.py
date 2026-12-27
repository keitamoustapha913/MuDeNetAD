"""Measure standalone detections and replay the shared checks on empty maps."""

import sys

from .extent_mass_results import read
from .five_product_audit import audit
from .rare_confirm_results import current as before


def replay(evidence, method, prior=None):
    if prior is not None and prior.keys() != evidence.keys():
        raise ValueError("Different products")
    out = {}
    for name, item in evidence.items():
        rows = item["test"]
        if prior is not None and prior[name].keys() != rows.keys():
            raise ValueError("Different photos")
        out[name] = {}
        for key, (truth, pairs) in rows.items():
            row = [truth, *pairs[method]]
            if prior is not None:
                old = prior[name][key]
                if old[0] != truth:
                    raise ValueError("Different truth counts")
                if old[2]:
                    row = old
            out[name][key] = row
    return out


if __name__ == "__main__":
    data = read("finish_spread" if "--spread" in sys.argv else "finish_context")
    for idx, seed in enumerate(("42", "7")):
        prior = before(seed)
        for label, j in [
            ("fixed", 0),
            ("shared", 1 + idx),
            ("relative", 3 + idx),
            ("transfer", 5 + idx),
        ]:
            alone = replay(data, j)
            merged = replay(data, j, prior)
            print(seed, label)
            print(
                "Standalone structural",
                next(
                    v
                    for n, g, v in audit(alone)
                    if n == "all" and g == "structural_anomalies"
                ),
            )
            print(
                "Updated",
                [
                    (n, k, v)
                    for n, d in merged.items()
                    for k, v in d.items()
                    if v != prior[n][k]
                ],
            )
            print(
                "Combined system structural",
                next(
                    v
                    for n, g, v in audit(merged)
                    if n == "all" and g == "structural_anomalies"
                ),
            )
