"""Audit complete counts and distinguish genuine grouping from shuffled controls."""

import json
import lzma
from collections import Counter

from .five_product_audit import COUNTS, SPLITS, metrics


def report(data):
    if data.keys() != COUNTS.keys():
        raise ValueError("Missing products")
    for n, (info, rows) in data.items():
        if info["separation"] <= 1:
            if rows:
                raise ValueError("Predictions without stable population")
            continue
        if Counter(k.split("/")[0] for k in rows) != dict(
            zip(SPLITS, COUNTS[n], strict=True)
        ):
            raise ValueError("Missing images")
        for mode in (
            "count",
            "learn42",
            "learn7",
            "shuffle42",
            "shuffle7",
            "both42",
            "both7",
            "presence42",
            "presence7",
            "bounds42",
            "bounds7",
        ):
            selected = [
                (k.split("/")[0], r[mode])
                for k, (count, r) in rows.items()
                if not k.startswith("structural_anomalies/")
            ]
            equal = [
                (k, r[mode])
                for k, (count, r) in rows.items()
                if k.startswith("logical_anomalies/") and count == info["count"]
            ]
            yield (
                n,
                mode,
                metrics(selected, 80),
                len(equal),
                sum(v[1] > 0 for _, v in equal),
            )


if __name__ == "__main__":
    with lzma.open("normal_parts_peak_set_full.xz", "rt") as f:
        data = json.load(f)
    for n, mode, (pooled, mean, misses, alarms, _), same, hits in report(data):
        print(n, mode, f"{pooled:.2f} {mean:.2f}", misses, alarms, hits, same)
