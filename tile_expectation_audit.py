"""Cross-check repeated fits and combine localization scores across products."""

import json
import sys
from pathlib import Path

from fine_message_audit import aggregate
from fine_support_audit import read


def check(first, second):
    original = read(first)
    repeat = read(second)
    if len(original) != 5 or original.keys() != repeat.keys():
        raise ValueError("Expected five paired products")
    for key, report in original.items():
        other = repeat[key]
        if report["mse"] != other["mse"] or any(
            report[k]["mixture"] != other[k]["mixture"] for k in ("limits", "results")
        ):
            raise ValueError("Prediction fit changed")
    scores = {}
    for products in (original, repeat):
        for method in next(iter(products.values()))["results"]:
            scores[method] = {
                group: aggregate(products, method, group)
                for group in ("logical_anomalies", "structural_anomalies", "combined")
            }
    for method in next(iter(repeat.values()))["ranking"]:
        rows = [p["ranking"][method] for p in repeat.values()]
        scores[method]["diagnostic"] = {
            "peak_hits": sum(r["peak_hits"] for r in rows),
            "best_mean": sum(r["n"] * r["best_mean"] for r in rows)
            / sum(r["n"] for r in rows),
        }
    return scores


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:])), allow_nan=False))
