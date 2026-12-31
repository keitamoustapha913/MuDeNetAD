"""Audit repairs against the prior predictor and count paired localization changes."""

import argparse
import json
import math
from pathlib import Path

from .distant_prediction_results import audit, summarize_methods
from .read_report import read_report
from .verified_pair_results import validate

METHODS = (
    "direct",
    "total",
    "cell",
    "global",
    "outside",
    "42_plain",
    "42_repair",
    "7_plain",
    "7_repair",
)


SHIFTED = ("direct", "42_plain", "42_repair", "7_plain", "7_repair")


def unshift(rows):
    clean = {}
    for key, (t, maps) in rows.items():
        for name in SHIFTED:
            h, p = maps[name + "_shift"]
            validate([t, h, p], t)
            if p != maps[name][-1]:
                raise ValueError("Shift changed area")
        clean[key] = [t, {k: v for k, v in maps.items() if not k.endswith("_shift")}]
    return clean


def verify(record, old):
    record = {
        **record,
        "images": unshift(record["images"]),
        "stress": unshift(record["stress"]),
    }
    val = old["validation"]["linear"]
    audit(record, {"validation": val, "images": old["images"]}, METHODS)
    for a, b in zip(record["validation"]["direct"], val, strict=True):
        if not math.isclose(a, b, abs_tol=1e-4, rel_tol=1e-4):
            raise ValueError("Changed validation peak")
    for key, (_, maps) in record["images"].items():
        if not math.isclose(
            maps["direct"][0],
            old["images"][key][1]["linear"][0],
            abs_tol=1e-4,
            rel_tol=1e-4,
        ):
            raise ValueError("Changed test peak")
    good = {k.split("/")[1] for k in old["images"] if k.startswith("good/")}
    if good != record["stress"].keys() or any(
        not t for t, _ in record["stress"].values()
    ):
        raise ValueError("Missing synthetic exchanges")
    audit(
        {"images": record["stress"], "validation": record["validation"]},
        {"images": record["stress"], "validation": val},
        METHODS,
    )


def paired(rows, baseline, method):
    wins = losses = 0
    for t, maps in rows:
        a, b = maps[baseline][-2:]
        c, d = maps[method][-2:]
        diff = c * (t + b) - a * (t + d)
        wins += diff > 0
        losses += diff < 0
    return {"better": wins, "worse": losses, "equal": len(rows) - wins - losses}


def run(root, archive):
    data = read_report(archive)
    old = json.loads(
        (root / "normal_parts_distant_prediction_results.json").read_text()
    )
    if data.keys() != old.keys():
        raise ValueError("Different product sets")
    for name, r in data.items():
        verify(r, old[name])
    result = summarize_methods(data, METHODS)
    stress = [v for r in data.values() for v in r["stress"].values()]
    logical = [
        v
        for r in data.values()
        for k, v in r["images"].items()
        if k.startswith("logical_anomalies/")
    ]
    for name, r in result.items():
        r["logical_alarms"] = sum(bool(m[name][3]) for _, m in logical)
        r["synthetic"] = (
            100
            * sum(2 * m[name][-2] / (t + m[name][-1]) for t, m in stress)
            / len(stress)
        )
        if name in SHIFTED:
            r["shifted"] = (
                100
                * sum(2 * m[name + "_shift"][0] / (t + m[name][-1]) for t, m in logical)
                / len(logical)
            )
        r["gated"] = {
            gate: 100
            * sum(2 * m[name][-2] / (t + m[name][-1]) for t, m in logical if m[gate][3])
            / len(logical)
            for gate in ("direct", "total", name)
        }
        baseline = {
            "global": "cell",
            "42_repair": "42_plain",
            "7_repair": "7_plain",
        }.get(name, "direct")
        r["paired"] = {
            "baseline": baseline,
            "logical": paired(logical, baseline, name),
            "synthetic": paired(stress, baseline, name),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_context_repair_results.json.xz"),
    )
    print(json.dumps(run(Path("."), parser.parse_args().archive), allow_nan=False))
