"""Recount response proposals and verify the unmodified network predictions."""

import argparse
import json
import math
from pathlib import Path

from . import closed_edges_results as prior
from .dense_paste_results import report
from .logical_scan_results import summarize
from .read_report import read_report
from .spatial_response import JointPeak
from .verified_pair_results import validate

MODES = ("original", "logit", "shifted_logit", "input", "shifted", "hidden", "random")


def audit(record, old):
    limits = record["limits"]
    if (
        set(limits) != set(MODES)
        or not all(math.isfinite(x) for x in limits.values())
        or limits["original"] != old["limit"]
    ):
        raise ValueError("Invalid normal calibration")
    peaks = record["validation"]
    if (
        len(peaks) < 4
        or any(
            set(row) != set(MODES) or not all(math.isfinite(z) for z in row.values())
            for row in peaks
        )
        or any(max(row[k] for row in peaks) != limits[k] for k in MODES)
    ):
        raise ValueError("Invalid normal maxima")
    for group in ("stress", "images"):
        if record[group].keys() != old[group].keys():
            raise ValueError("Incomplete coverage")
        for key, (t, maps) in record[group].items():
            if set(maps) != set(MODES) or [t, *maps["original"]] != old[group][key]:
                raise ValueError("Different network control")
            for h, p, s in maps.values():
                validate([t, h, p], t)
                if not p or not math.isfinite(s):
                    raise ValueError("Invalid region")


def alternatives(record):
    calibration = JointPeak.fit(record["validation"])
    ordered = sorted((r["hidden"] for r in record["validation"]), reverse=True)
    limits = {
        **record["limits"],
        "joint": calibration.limit,
        "second": ordered[1],
        "fourth": ordered[3],
    }
    out = {"limits": limits}
    for group in ("stress", "images"):
        out[group] = {}
        for key, (t, maps) in record[group].items():
            hidden = maps["hidden"]
            score = calibration.score(maps["original"][2], hidden[2])
            out[group][key] = [
                t,
                {
                    **maps,
                    "joint": [*hidden[:2], score],
                    "second": hidden,
                    "fourth": hidden,
                },
            ]
    return out


def auc(good, defects):
    """Probability of ranking a defect above a good photograph, with half credit for ties."""
    return (
        100
        * sum((a > b) + 0.5 * (a == b) for a in defects for b in good)
        / (len(good) * len(defects))
    )


def measure(record, rows, method):
    limit = record["limits"][method]
    groups = {
        "stress": [[t, *m[method]] for t, m in record["stress"].values()],
        "structural_anomalies": [],
        "logical_anomalies": [],
        "good": [],
    }
    changes = {}
    for key, (t, m) in record["images"].items():
        validate(rows[key], t)
        h, p, s = m[method]
        groups[key.split("/")[0]].append([t, h, p, s])
        if s > limit and not rows[key][2]:
            changes[key] = [t, h, p]
    good = [row[3] for row in groups["good"]]
    return {
        "auroc": {
            k: auc(good, [row[3] for row in v])
            for k, v in groups.items()
            if k != "good"
        },
        "proposals": {k: report(v, -math.inf) for k, v in groups.items()},
        "calibrated": {k: report(v, limit) for k, v in groups.items()},
        "changes": changes,
        "metrics": summarize(rows | changes),
    }


def aggregate(items):
    result = {}
    for mode in ("proposals", "calibrated"):
        result[mode] = {}
        for group in ("stress", "structural_anomalies", "logical_anomalies", "good"):
            samples = [p[mode][group] for p in items.values()]
            counts = {
                k: sum(s[k] for s in samples) for k in ("images", "alarms", "hits")
            }
            counts["mean"] = (
                sum(s["mean"] * s["images"] for s in samples) / counts["images"]
            )
            result[mode][group] = counts
    result["macro_auroc"] = {
        k: sum(item["auroc"][k] for item in items.values()) / len(items)
        for k in ("stress", "structural_anomalies", "logical_anomalies")
    }
    return result


def merge(directory, seed):
    """Use identical input features and image sets for both network fits."""

    def read(name):
        return json.loads((directory / name / f"{seed}.json").read_text())

    trained, random = read("trained"), read("random")
    if trained.keys() != random.keys():
        raise ValueError("Mismatched product sets")
    for name, r in trained.items():
        other = random[name]
        if r["limits"]["input"] != other["limits"]["input"]:
            raise ValueError("Mismatched input calibration")
        r["limits"]["random"] = other["limits"]["hidden"]
        for a, b in zip(r["validation"], other["validation"], strict=True):
            if a["input"] != b["input"]:
                raise ValueError("Inconsistent validation controls")
            a["random"] = b["hidden"]
        for group in ("stress", "images"):
            if r[group].keys() != other[group].keys():
                raise ValueError("Missing random controls")
            for key, (t, maps) in r[group].items():
                target, candidates = other[group][key]
                if t != target or maps["input"] != candidates["input"]:
                    raise ValueError("Mismatched input control")
                maps["random"] = candidates["hidden"]
    return trained


def run(root, directory=None):
    old = json.loads((root / "normal_parts_dense_paste_results.json").read_text())[
        "shared"
    ]
    data = (
        {s: merge(directory, s) for s in old}
        if directory
        else read_report(root / "normal_parts_spatial_response_results.json.xz")
    )
    if data.keys() != old.keys() or any(
        v.keys() != old[s].keys() for s, v in data.items()
    ):
        raise ValueError("Missing seeds or products")
    rows = prior.run(root, return_rows=True)
    results = {}
    for s, products in data.items():
        results[s] = {}
        for name, r in products.items():
            audit(r, old[s][name])
        if directory:
            continue
        products = {n: alternatives(r) for n, r in products.items()}
        for method in (*MODES, "second", "fourth", "joint"):
            items = {
                name: measure(r, rows[name][s], method) for name, r in products.items()
            }
            results[s][method] = {"summary": aggregate(items), "products": items}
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
