"""Recount logical localization and audit the held-out product experiment."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .read_report import read_report
from .set_context_check import auc
from .verified_pair_results import validate

METHODS = (
    "spatial",
    "linear",
    "linear_shuffled",
    *(
        str(s) + suffix
        for s in (42, 7)
        for suffix in ("", "_shuffled", "_gain", "_scale", "_swap", "_broken")
    ),
)


def audit(record, old, methods=METHODS):
    val = record["validation"]
    if set(val) != set(methods) or any(
        len(v) != len(old["validation"])
        or not all(math.isfinite(x) and x >= 0 for x in v)
        for v in val.values()
    ):
        raise ValueError("Invalid normal controls")
    if record["images"].keys() != old["images"].keys():
        raise ValueError("Missing test images")
    for key, (t, maps) in record["images"].items():
        if set(maps) != set(methods):
            raise ValueError("Missing comparison")
        for name, (peak, hit, h, p, h2, p2) in maps.items():
            for a, b in ((h, p), (h2, p2)):
                validate([t, a, b], old["images"][key][0])
            if (
                not math.isfinite(peak)
                or peak < 0
                or hit not in (0, 1)
                or (not t and hit)
                or (p and peak <= max(val[name]))
            ):
                raise ValueError("Invalid peak or alarm")
            if not 0 <= abs(h - h2) <= abs(p - p2) or (h - h2) * (p - p2) < 0:
                raise ValueError("Inconsistent nested thresholds")


def measure(images, method):
    rows = {}
    proposals = {}
    pointing = 0
    clean = []
    logical = []
    for key, (t, maps) in images.items():
        score, hit, h, p, h2, p2 = maps[method]
        rows[key] = [t, h, p]
        proposals[key] = [t, h2, p2]
        if key.startswith("logical_anomalies/"):
            pointing += hit
            logical.append(score)
        elif key.startswith("good/"):
            clean.append(score)
    return {
        "pointing": pointing,
        "auc": 100 * auc(clean, logical),
        "proposal": summarize(proposals)["logical_anomalies"]["mean"],
        "metrics": summarize(rows),
    }


def run(root, archive):
    ref = json.loads((root / "normal_parts_response_decoder_results.json").read_text())[
        "42"
    ]
    data = read_report(archive)
    if data.keys() != ref.keys():
        raise ValueError("Different products")
    for name, r in data.items():
        audit(r, ref[name])
    return summarize_methods(data, METHODS)


def summarize_methods(data, methods):
    result = {}
    for method in methods:
        products = {k: measure(r["images"], method) for k, r in data.items()}
        count = sum(
            p["metrics"]["logical_anomalies"]["defects"] for p in products.values()
        )
        result[method] = {
            "products": products,
            "pointing": sum(p["pointing"] for p in products.values()),
            "macro_auc": sum(p["auc"] for p in products.values()) / len(products),
            "clean": sum(p["metrics"]["clean"] for p in products.values()),
        }
        for mode in ("proposal", "calibrated"):
            result[method][mode] = (
                sum(
                    (
                        p["proposal"]
                        if mode == "proposal"
                        else p["metrics"]["logical_anomalies"]["mean"]
                    )
                    * p["metrics"]["logical_anomalies"]["defects"]
                    for p in products.values()
                )
                / count
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_distant_prediction_results.json.xz"),
    )
    print(json.dumps(run(Path("."), parser.parse_args().archive), allow_nan=False))
