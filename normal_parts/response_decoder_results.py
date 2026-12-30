"""Audit decoder controls, mask size and fallback predictions."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from . import closed_edges_results as prior
from .dense_paste_results import report
from .logical_scan_results import summarize
from .read_report import read_report
from .verified_pair_results import validate

HEADS = {"plain", "relative", "shifted"}


def audit(record, old):
    val = record["validation"]
    if (
        not val
        or len(val) != len(old["validation"])
        or any(
            row.keys() != HEADS or not all(map(math.isfinite, row.values()))
            for row in val
        )
    ):
        raise ValueError("Invalid normal controls")
    for group in ("stress", "images"):
        if record[group].keys() != old[group].keys():
            raise ValueError("Different image set")
        for key, (t, maps) in record[group].items():
            if maps.keys() != HEADS:
                raise ValueError("Missing classifier")
            truth = old[group][key][0]
            for peak, h, p, ha, pa in maps.values():
                validate([t, h, p], truth)
                validate([t, ha, pa], truth)
                if not math.isfinite(peak) or not p or not 0 <= ha - h <= pa - p:
                    raise ValueError("Invalid mask containment")


def shape_stats(rows):
    hits = [(t, h, p) for t, h, p, _ in rows if h]
    if not hits:
        return {}
    return {
        "size_ratio": median(p / t for t, h, p in hits),
        "precision": median(h / p for t, h, p in hits),
        "recall": median(h / t for t, h, p in hits),
    }


def measure(products, previous, base, seed):
    data = defaultdict(lambda: defaultdict(list))
    fallback = {}
    paired = defaultdict(lambda: {"better": 0, "worse": 0, "equal": 0})
    for product, r in products.items():
        old = previous[product]
        rows = base[product][seed]
        changes = {}
        limits = {k: max(v[k] for v in r["validation"]) for k in HEADS}
        for split in ("stress", "images"):
            for key, (t, maps) in r[split].items():
                groups = ["stress"]
                empty = False
                if split == "images":
                    validate(rows[key], t)
                    groups = [key.split("/")[0]]
                    empty = not rows[key][2]
                    if empty:
                        groups.append("empty_" + groups[0])
                candidates = old[split][key][1]
                best = max(candidates, key=lambda row: row[0] / (t + row[1]))

                def add(name, h, p, accepted=True, groups=groups, t=t):
                    for group in groups:
                        data[name][group].append((t, h, p, int(accepted)))

                add("oracle", *best[:2])
                add("peak", *candidates[0][:2])
                score, hit, area, _, _ = maps["relative"]
                if t and score > limits["relative"]:
                    old_hit, old_area = candidates[0][:2]
                    diff = hit * (t + old_area) - old_hit * (t + area)
                    outcome = "better" if diff > 0 else "worse" if diff < 0 else "equal"
                    paired[groups[0]][outcome] += 1
                for name, (score, h, p, ha, pa) in maps.items():
                    passed = score > limits[name]
                    add(name, h, p)
                    add(name + "_all", ha, pa)
                    add(name + "_accepted", h, p, passed)
                    add(name + "_all_accepted", ha, pa, passed)
                    add(name + "_peak_mask", *candidates[0][:2], passed)
                    if empty and passed and name == "relative":
                        changes[key] = [t, h, p]
        fallback[product] = {"changes": changes, "metrics": summarize(rows | changes)}
    return {
        "fallback": fallback,
        "paired": paired,
        "groups": {
            name: {
                k: {**report(v, 0), **shape_stats([r for r in v if r[3]])}
                for k, v in groups.items()
            }
            for name, groups in data.items()
        },
    }


def run(root, directory=None):
    old = read_report(root / "normal_parts_response_candidates_results.json.xz")
    data = (
        {s: json.loads((directory / f"{s}.json").read_text()) for s in old}
        if directory
        else json.loads(
            (root / "normal_parts_response_decoder_results.json").read_text()
        )
    )
    if data.keys() != old.keys() or any(
        v.keys() != old[s].keys() for s, v in data.items()
    ):
        raise ValueError("Missing seed or product")
    for seed, products in data.items():
        for product, r in products.items():
            audit(r, old[seed][product])
    if directory:
        return data
    base = prior.run(root, return_rows=True)
    return {s: measure(products, old[s], base, s) for s, products in data.items()}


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
