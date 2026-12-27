"""Measure the effect of verifying extra mobile candidates on all photos."""

import math

from .rank_surplus_results import METHODS
from .site_retry_results import audit, read
from .site_retry_results import runs as prior
from .site_unexplained_results import mobile
from .verified_pair_results import validate

CONTROLS = (*METHODS[1:], "empty", "disjoint", "confirmed")


def apply(rows, record, method="confirmed"):
    limits = record["limits"]
    if limits.keys() != {"verified", "raw"} or not all(
        map(math.isfinite, limits.values())
    ):
        raise ValueError("Invalid normal limits")
    if rows.keys() != record["images"].keys() or method not in CONTROLS:
        raise ValueError("Different mobile photographs or unknown check")
    out = rows.copy()
    for k, (truth, scores, masks) in record["images"].items():
        validate(rows[k], truth)
        if scores.keys() != limits.keys() or not all(
            map(math.isfinite, scores.values())
        ):
            raise ValueError("Invalid scores")
        for name, (h, p) in masks.items():
            key = "verified" if name in ("combined", "disjoint") else name.split("_")[0]
            if (
                name not in (*METHODS[1:], "disjoint")
                or scores[key] <= limits[key]
                or not p
            ):
                raise ValueError("Unsupported surplus")
            validate([truth, h, p], truth)
        if "disjoint" in masks and masks["disjoint"] != masks.get("combined"):
            raise ValueError("Different disjoint proposal")
        if method == "empty" and rows[k][2]:
            continue
        if method == "confirmed" and scores["raw"] <= 0:
            continue
        choice = {"empty": "combined", "confirmed": "disjoint"}.get(method, method)
        if choice in masks:
            out[k] = [truth, *masks[choice]]
    return out


def runs(verbose=False):
    data = read("site_disjoint")
    result = {}
    for s, (d, a) in prior().items():
        if data[s].keys() != mobile():
            raise ValueError("Different mobile route")
        for method in CONTROLS if verbose else ["confirmed"]:
            out = d.copy()
            for n, record in data[s].items():
                out[n] = apply(d[n], record, method)
            if method == "confirmed":
                result[s] = (out, a)
            if verbose:
                print(
                    s,
                    method,
                    [
                        (n, g, round(score, 4), round(m, 4), x, b)
                        for n, g, (score, m, x, b, ok) in audit(out)
                        if n in data[s]
                    ],
                )
                print(
                    [(k, v) for n in data[s] for k, v in out[n].items() if v != d[n][k]]
                )
    return result


if __name__ == "__main__":
    runs(True)
