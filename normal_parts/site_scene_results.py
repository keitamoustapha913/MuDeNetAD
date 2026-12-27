"""Audit whole-frame predictions on top of the shared selector."""

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .site_match_results import baseline, report
from .site_scene import global_changes


def decisions(record, method):
    v = np.asarray(record["scores"][method])
    n = record["n"]
    keys = record["keys"]
    if (
        n < 2
        or v.shape != (n + len(keys),)
        or len(set(keys)) != len(keys)
        or not np.isfinite(v).all()
    ):
        raise ValueError("Invalid scene scores")
    return dict(zip(keys, global_changes(v, n), strict=True))


def apply(rows, evidence, method, *, resize_only=False):
    if rows.keys() != evidence.keys():
        raise ValueError("Different products")
    out = {}
    for name, r in rows.items():
        flags = decisions(evidence[name], method)
        if flags.keys() != r.keys():
            raise ValueError("Different photos")
        area = evidence[name]["area"]
        out[name] = {
            k: [v[0], v[0], area] if flags[k] and (v[2] or not resize_only) else v
            for k, v in r.items()
        }
    return out


if __name__ == "__main__":
    data = read("site_scene")
    for seed in ("42", "7"):
        old = baseline(seed)
        for method in (seed, "transfer" + seed):
            rows = apply(old, data, method)
            print(method, report(rows)[0])
            resized = apply(old, data, method, resize_only=True)
            print("resize", method, report(resized)[0])
            for name, g, (dice, mean, miss, alarm, _) in audit(rows):
                if g == "logical_anomalies" and name != "all":
                    flags = decisions(data[name], method)
                    marked = [r[0] for k, r in rows[name].items() if flags[k]]
                    print(
                        name,
                        round(dice, 2),
                        round(mean, 2),
                        miss,
                        alarm,
                        len(marked),
                        marked.count(data[name]["area"]),
                    )
