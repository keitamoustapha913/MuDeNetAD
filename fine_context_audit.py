"""Audit fine masks and replay a fallback only for empty baseline predictions."""

import json
import lzma
import math
import sys
from pathlib import Path

from dense_region_audit import audit
from normal_parts.live_evaluate import score


def check_growth(results):
    for small, large in [
        ("tight", "positive"),
        ("positive", "standard"),
        ("tight", "bounded"),
        ("bounded", "wide"),
        ("positive", "wide"),
    ]:
        left, right = results[small]["alerts"], results[large]["alerts"]
        if left.keys() != right.keys():
            raise ValueError("Growth changed the seed photo set")
        for key, (_, hits, area) in left.items():
            _, more, total = right[key]
            if hits > more or area - hits > total - more:
                raise ValueError("Region counts violate containment")


def check_expectation(base, report):
    estimates = {"location", "surround", "mixture"}
    expected = (
        {"residual", "scaled", "likelihood", "mixture"}
        if "ranking" in report
        else estimates
    )
    if set(report["mse"]) != estimates or any(
        set(report[k]) != expected for k in report if k != "mse"
    ):
        raise ValueError("Incomplete color prediction comparison")
    if any(not math.isfinite(mse) or mse < 0 for mse in report["mse"].values()):
        raise ValueError("Invalid healthy error")
    for peak, grow in report["limits"].values():
        if not all(map(math.isfinite, (peak, grow))) or grow > peak:
            raise ValueError("Invalid prediction diagnostics")
    count = sum(key.startswith("structural_anomalies/") for key in base)
    for row in report.get("ranking", {}).values():
        if (
            row["n"] != count
            or not 0 <= row["peak_hits"] <= count
            or not 0 <= row["best_mean"] <= 100
        ):
            raise ValueError("Invalid ranking summary")


def verify(base, report):
    if set(report) == {"limits", "positive", "total", "results"}:
        expected = {"peak", "mass", "learned"}
        if (
            set(report["limits"]) != expected
            or set(report["results"]) != expected
            or not all(map(math.isfinite, report["limits"].values()))
            or not 0 < report["positive"] < report["total"]
        ):
            raise ValueError("Invalid proposal comparison")
        results = report["results"]
    elif set(report) in (
        {"limits", "mse", "results"},
        {"limits", "mse", "results", "ranking"},
    ):
        check_expectation(base, report)
        results = report["results"]
    elif set(report) == {"limits", "results"}:
        expected = {"raw", "neighbors", "edges"}
        if (
            set(report["limits"]) != expected
            or set(report["results"]) != expected
            or not all(map(math.isfinite, report["limits"].values()))
        ):
            raise ValueError("Invalid refinement comparison")
        results = report["results"]
    elif set(report) == {"uniform", "hard"}:
        for row in report.values():
            peaks = row["validation_peaks"]
            if not peaks or not all(map(math.isfinite, peaks)):
                raise ValueError("Invalid healthy peaks")
        results = report
    elif (
        set(report) == {"limit", "results"}
        and math.isfinite(report["limit"])
        and set(report["results"])
        in ({"3", "6", "12"}, {"standard", "positive", "wide", "bounded", "tight"})
    ):
        results = report["results"]
    else:
        raise ValueError("Incomplete comparison")
    if "bounded" in results:
        check_growth(results)
    out = {}
    for width, row in results.items():
        audit(base, row)
        updates = {k: v for k, v in row["alerts"].items() if base[k][2] == 0}
        out[width] = {
            "empty_updates": updates,
            "structural": score({**base, **updates}, "structural_anomalies"),
        }
    return out


def evaluate(reference, paired, first, second):
    groups = {42: {}, 7: {}}
    with reference.open() as stream:
        summary = json.loads(next(stream))
        if summary["seed"] != 42:
            raise ValueError("Wrong baseline")
        for line in stream:
            product, key, a, h, p = line.split()
            rows = groups[42].setdefault(product, {})
            if key in rows:
                raise ValueError("Duplicate reference")
            rows[key] = list(map(int, (a, h, p)))
    for line in paired.read_text().splitlines():
        product, key, a, h, p, _, _ = line.split()
        rows = groups[7].setdefault(product, {})
        if key in rows or int(a) != groups[42][product][key][0]:
            raise ValueError("Inconsistent paired reference")
        rows[key] = list(map(int, (a, h, p)))
    expected = set(summary["products"])
    for seed, products in groups.items():
        if set(products) != expected:
            raise ValueError("Missing product")
        for name, rows in products.items():
            if rows.keys() != groups[42][name].keys():
                raise ValueError("Missing paired image")
            if (
                seed == 42
                and score(rows, "combined") != summary["products"][name]["combined"]
            ):
                raise ValueError("Reference mismatch")
    output = {}
    for seed, file in [(42, first), (7, second)]:
        with lzma.open(file, "rt") if file.suffix == ".xz" else file.open() as handle:
            reports = list(map(json.loads, handle))
        if len(reports) != len(expected) or set(dict(reports)) != expected:
            raise ValueError("Incomplete results")
        output[seed] = {name: verify(groups[seed][name], r) for name, r in reports}
    return output


if __name__ == "__main__":
    print(json.dumps(evaluate(*map(Path, sys.argv[1:])), allow_nan=False))
