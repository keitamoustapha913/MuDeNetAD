"""Recount real single-deficit masks and compare hidden-position estimates."""

import argparse
import json
import math
from pathlib import Path

from .verified_pair_results import validate

METHODS = ("center", "linear", "kernel", "slots", "shared", "held", "shuffled")


def audit(record, reference, baseline, seed):
    good = record["good"]
    previous = baseline["baseline"][seed]["0"]
    for key in ("val", "good"):
        d = record[key]
        if (
            d["count"] <= 0
            or set(d["errors"]) != set(METHODS)
            or not all(math.isfinite(x) and x >= 0 for x in d["errors"].values())
        ):
            raise ValueError("Invalid deletion study")
    if good["count"] != baseline["deletions"] or not math.isclose(
        good["errors"]["slots"], previous["test"]["slots"], abs_tol=1e-5
    ):
        raise ValueError("Different slot baseline")
    if reference["usable"] != ("vacancy" in record):
        raise ValueError("Different vacancy eligibility")
    if not reference["usable"]:
        return None
    original = reference["original"]
    candidates = {
        group + "/" + key: item
        for group, values in original["groups"].items()
        for key, item in values["candidates"].items()
    }
    report = record["vacancy"]
    limits = report["limits"]
    if (
        candidates.keys() != report["images"].keys()
        or set(limits) != set(METHODS)
        or not all(0 <= v <= 1 for v in limits.values())
        or not math.isclose(limits["slots"], original["limits"]["fixed"], abs_tol=1e-6)
    ):
        raise ValueError("Different proposals or limits")
    for key, (t, masks) in report["images"].items():
        old = candidates[key]
        if (
            set(masks) != set(METHODS)
            or t != old["foreground"]
            or masks["slots"][:2] != old["fixed"][:2]
            or not math.isclose(masks["slots"][2], old["fixed"][2], abs_tol=1e-6)
        ):
            raise ValueError("Different vacancy baseline")
        for h, p, v in masks.values():
            validate([t, h, p], t)
            if not 0 <= v <= 1:
                raise ValueError("Invalid presence score")
    return report


def measure(report, method, *, select=None):
    alarms = {"good": 0, "logical_anomalies": 0, "structural_anomalies": 0}
    dice = []
    total = 0
    hit = 0
    area = 0
    for key, (t, masks) in report["images"].items():
        group = key.split("/")[0]
        selected = select(masks) if select else method
        h = p = 0
        if selected is not None:
            hits, area_predicted, score = masks[selected]
            if score < report["limits"][selected]:
                h, p = hits, area_predicted
        if p:
            alarms[group] += 1
        if group == "logical_anomalies":
            dice.append(2 * h / (t + p))
            total += t
            hit += h
            area += p
    return {
        "alarms": alarms,
        "logical_candidates": len(dice),
        "mean": 100 * sum(dice) / len(dice) if dice else None,
        "pooled": 200 * hit / (total + area) if total else None,
    }


def run(root, directory=None):
    roles = json.loads(
        (root / "normal_parts_role_completion_results.json").read_text()
    )["runs"]
    masks = json.loads((root / "normal_parts_role_vacancy_results.json").read_text())
    archive = (
        {s: json.loads((directory / f"{s}.json").read_text()) for s in ("42", "7")}
        if directory
        else json.loads(
            (root / "normal_parts_shared_completion_results.json").read_text()
        )
    )
    if set(archive) != {"42", "7"} or any(
        products.keys() != roles.keys() for products in archive.values()
    ):
        raise ValueError("Incomplete coverage")
    result = {}
    for seed, products in archive.items():
        vacancies = {}
        for name, record in products.items():
            study = audit(record, masks[name][seed], roles[name][seed], seed)
            if study is not None:
                vacancies[name] = {method: measure(study, method) for method in METHODS}
        result[seed] = {
            "rmse": {
                method: sum(r["good"]["errors"][method] for r in products.values())
                / len(products)
                for method in METHODS
            },
            "vacancies": vacancies,
        }
    return archive if directory else result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
