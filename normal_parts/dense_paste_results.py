"""Audit shared dense localization, including abstentions and clean images."""

import argparse
import json
import math
from pathlib import Path

from . import closed_edges_results as prior
from .logical_scan_results import summarize
from .read_report import read_report
from .verified_pair_results import validate


def audit(rows, reference):
    if not math.isfinite(rows["limit"]):
        raise ValueError("Non-finite normal limit")
    for group in ("stress", "local", "images"):
        old = reference["images" if group == "images" else "stress"]
        if rows[group].keys() != old.keys():
            raise ValueError("Incomplete image coverage")
        for key, (t, h, p, s) in rows[group].items():
            validate([t, h, p], old[key][0])
            if not p or not math.isfinite(s):
                raise ValueError("Invalid proposal")


def report(rows, limit):
    """Count every positive image, including images where the model abstains."""
    n = len(rows)
    selected = [(t, h, p) if s > limit else (t, 0, 0) for t, h, p, s in rows]
    return {
        "images": n,
        "alarms": sum(p > 0 for _, _, p in selected),
        "hits": sum(h > 0 for _, h, _ in selected),
        "mean": 100 * sum(2 * h / (t + p) if t else 0 for t, h, p in selected) / n,
    }


def measure(record, base):
    limit = record["limit"]
    real = record["images"]
    groups = {k: list(record[k].values()) for k in ("stress", "local")}
    for group in ("good", "structural_anomalies", "logical_anomalies"):
        groups[group] = [row for k, row in real.items() if k.startswith(group + "/")]
    changes = {}
    positive = {}
    for key, (t, h, p, s) in real.items():
        validate(base[key], t)
        if not base[key][2] and s > limit:
            changes[key] = [t, h, p]
            if s > 0:
                positive[key] = [t, h, p]
    return {
        "proposals": {k: report(rows, -math.inf) for k, rows in groups.items()},
        "calibrated": {k: report(rows, limit) for k, rows in groups.items()},
        "positive": {k: report(rows, max(0, limit)) for k, rows in groups.items()},
        "positive_changes": positive,
        "positive_metrics": summarize(base | positive),
        "changes": changes,
        "metrics": summarize(base | changes),
    }


def combine(products):
    combined = {}
    for mode in ("proposals", "calibrated", "positive"):
        combined[mode] = {}
        for group in (
            "stress",
            "local",
            "good",
            "structural_anomalies",
            "logical_anomalies",
        ):
            samples = [p[mode][group] for p in products.values()]
            counts = {
                key: sum(s[key] for s in samples)
                for key in ("images", "alarms", "hits")
            }
            counts["mean"] = (
                sum(s["mean"] * s["images"] for s in samples) / counts["images"]
            )
            combined[mode][group] = counts
    return combined


def run(root, directory=None):
    old = read_report(root / "normal_parts_outline_pairs_results.json.xz")
    data = (
        {
            variant: {
                s: json.loads((directory / variant / f"{s}.json").read_text())
                for s in ("42", "7")
            }
            for variant in ("shared", "held")
        }
        if directory
        else read_report(root / "normal_parts_dense_paste_results.json.xz")
    )
    if set(data) != {"shared", "held"}:
        raise ValueError("Missing comparisons")
    base = prior.run(root, return_rows=True)
    results = {}
    for variant, runs in data.items():
        expected = old.keys() if variant == "shared" else {"breakfast_box"}
        if set(runs) != {"42", "7"} or any(p.keys() != expected for p in runs.values()):
            raise ValueError("Missing products or seeds")
        results[variant] = {}
        for seed, products in runs.items():
            evaluated = {}
            for name, r in products.items():
                audit(r, old[name])
                evaluated[name] = measure(r, base[name][seed])
            results[variant][seed] = {
                "products": evaluated,
                "summary": combine(evaluated),
            }
    return data if directory else results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    print(
        json.dumps(
            run(Path("."), parser.parse_args().directory),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
