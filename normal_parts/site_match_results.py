"""Replay alternative alarms with unchanged neural outlines."""

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .site_route_results import current as original
from .site_route_results import with_frame


def decisions(record, method, index):
    n = record["n"]
    values = np.asarray(record["scores"][method])[:, index]
    keys = record["keys"]
    if (
        n < 2
        or len(set(keys)) != len(keys)
        or len(values) != n + len(keys)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid photo scores")
    return dict(zip(keys, values[n:] > values[:n].max(), strict=True))


def apply(base, proposals, discovery, evidence, seed, method, index):
    if not base.keys() == proposals.keys() == discovery.keys() == evidence.keys():
        raise ValueError("Different products")
    out = {}
    for name, rows in base.items():
        updated = rows.copy()
        if discovery[name][0]["separation"] <= 1:
            flags = decisions(evidence[name], method, index)
            if (
                flags.keys() != rows.keys()
                or proposals[name]["images"].keys() != rows.keys()
            ):
                raise ValueError("Different photos")
            for key, prior in rows.items():
                if not prior[2] and flags[key]:
                    updated[key] = [
                        prior[0],
                        *proposals[name]["images"][key]["region" + seed],
                    ]
        out[name] = updated
    return out


def baseline(seed):
    return with_frame(original(seed), seed)


def report(rows):
    by_product = []
    total = {}
    for name, g, (score, m, miss, alarms, _) in audit(rows):
        if name == "all":
            total[g] = [round(score, 2), round(m, 2), miss, alarms]
        elif g == "logical_anomalies":
            by_product.append((miss, alarms))
    return total, by_product


if __name__ == "__main__":
    data = [read(m) for m in ["block_blend", "site_set", "site_match"]]
    for s in ("42", "7"):
        old = baseline(s)
        print(s, "original", report(old))
        for mode in ("local", "condition", "gap", s, "transfer" + s):
            for i, aggregation in enumerate(("peak", "area", "mean")):
                rows = apply(old, *data, s, mode, i)
                summary, groups = report(rows)
                print(
                    s,
                    mode,
                    aggregation,
                    *summary["logical_anomalies"],
                    summary["structural_anomalies"][0],
                    summary["combined"][0],
                    groups[0],
                    groups[1],
                    groups[-1],
                )
