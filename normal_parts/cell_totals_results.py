"""Recount fixed masks, including rejected logical images and clean alarms."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .logical_scan_results import summarize
from .read_report import read_report
from .set_context_check import auc
from .verified_pair_results import validate

BASE = ("raw", "random", "shuffled", "learned")


def audit(record, old):
    val = record["validation"]
    n = len(old["validation"])
    if val.keys() != set(BASE) or record["ratios"].keys() != set(BASE):
        raise ValueError("Missing controls")
    for v in [*val.values(), record["normal"]]:
        if len(v) != n or not all(map(math.isfinite, v)):
            raise ValueError("Invalid normal controls")
    for k, r in record["ratios"].items():
        if len(r) != (10 if k == "raw" else 8) or not all(
            math.isfinite(x) and x >= 0 for x in r
        ):
            raise ValueError("Invalid variance ratios")
    if record["images"].keys() != old["images"].keys():
        raise ValueError("Different image set")
    good = []
    areas = set()
    for key, (t, maps) in record["images"].items():
        if maps.keys() != set(BASE) | {"region"} or type(maps["region"][3]) is not bool:
            raise ValueError("Missing decision")
        areas.add(maps["region"][2])
        for v in maps.values():
            score, h, p = v[:3]
            validate([t, h, p], old["images"][key][0])
            if not math.isfinite(score):
                raise ValueError("Invalid score")
        if key.startswith("good/"):
            good.append(maps["region"])
    stress = record["stress"]
    if len(areas) != 1 or len(stress) != 7 or any(len(v) != len(good) for v in stress):
        raise ValueError("Incomplete intervention records")
    for v, (score, missing) in zip(good, stress[0], strict=True):
        if not math.isclose(v[0], score, abs_tol=1e-5) or v[3] != missing:
            raise ValueError("Changed original")
    if any(not math.isfinite(s) or m not in (0, 1) for row in stress for s, m in row):
        raise ValueError("Invalid intervention result")


def measure(record, method):
    name = method if method in BASE else "region"
    limit = max(record["normal"] if name == "region" else record["validation"][name])
    rows = {}
    clean = []
    logical = []
    proposals = []
    selected = 0
    for key, (t, maps) in record["images"].items():
        s = maps[name][0]
        mask = name
        if method == "local" or (method == "adaptive" and not maps["region"][3]):
            mask = "learned"
        h, p = maps[mask][1:3]
        rows[key] = [t, h, p] if s > limit else [t, 0, 0]
        if key.startswith("good/"):
            clean.append(s)
        if key.startswith("logical_anomalies/"):
            logical.append(s)
            proposals.append(2 * h / (t + p))
            selected += int(s > limit)
    return {
        "auc": 100 * auc(clean, logical),
        "accepted": selected,
        "proposal": 100 * sum(proposals) / len(proposals),
        "metrics": summarize(rows),
    }


def detail(record):
    stress = record["stress"]
    labels = [(s, m, i % 2) for i, row in enumerate(stress) if i for s, m in row]
    return {
        "ratios": {k: median(r) for k, r in record["ratios"].items()},
        "direction": 100 * sum(m == label for s, m, label in labels) / len(labels),
        "synthetic_auc": 100
        * auc([s for s, _ in stress[0]], [s for s, _, _ in labels]),
        "methods": {
            k: measure(record, k) for k in (*BASE, "local", "region", "adaptive")
        },
    }


def run(root, archive):
    old = read_report(root / "normal_parts_context_pool_results.json.xz")
    collect = archive.is_dir()
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in ("42", "7")}
        if collect
        else json.loads(archive.read_text())
    )
    if data.keys() != {"42", "7"} or any(v.keys() != old.keys() for v in data.values()):
        raise ValueError("Missing seed or product")
    out = {}
    for seed, products in data.items():
        out[seed] = {}
        for name, r in products.items():
            audit(r, old[name][seed])
            if seed == "7":
                ref = data["42"][name]
                if r["validation"]["raw"] != ref["validation"]["raw"] or any(
                    m["raw"] != ref["images"][key][1]["raw"]
                    for key, (_, m) in r["images"].items()
                ):
                    raise ValueError("Raw control changed")
            out[seed][name] = detail(r)
    return data if collect else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_cell_totals_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
