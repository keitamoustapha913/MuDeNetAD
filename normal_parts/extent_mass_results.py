"""Recount missing-part variants from per-image neural scores and pixel areas."""

import json
import lzma

import numpy as np

from .extent_reliability import combine
from .logical_scan_results import summarize


def decisions(center, amount, centers, amounts):
    weak = center < min(centers)
    small = amount < min(amounts)
    return {
        "center": weak,
        "total": small,
        "both": weak and small,
        "fraction": weak and amount < 0.8 * np.median(amounts),
    }


def evaluate(dense, material, rounds, seed):
    original = combine(dense, int(seed))["max"]
    if (
        original.keys() != material["details"].keys()
        or original.keys() != rounds.keys()
    ):
        raise ValueError("Mismatched image sets")
    centers = [row[0][1] for row in dense["validation"]]
    variants = {}
    for key, prior in original.items():
        amount, region = material["details"][key]
        box = rounds[key][1]["bounds" + seed]
        if not prior[0] == region[0] == box[0]:
            raise ValueError("Mismatched ground truth areas")
        tests = decisions(
            dense["details"][key][0][1], amount, centers, material["validation"]
        )
        for name, replace in {"base": False, **tests}.items():
            variants.setdefault(name, {})[key] = region if replace else prior
            variants.setdefault("box_" + name, {})[key] = (
                region if replace else (box if box[2] else prior)
            )
    return variants


def read(name):
    with lzma.open(f"normal_parts_{name}.xz") as f:
        return json.load(f)


def report():
    dense = read("extent_dense")
    rounds = read("peak_set_full")
    materials = read("extent_mass")
    if set(materials) != {k for k, d in dense.items() if len(d["sizes"]) == 2}:
        raise ValueError("Missing paired populations")
    for name, runs in materials.items():
        for seed in ("42", "7"):
            yield (
                name,
                seed,
                evaluate(dense[name][seed], runs[seed], rounds[name][1], seed),
            )


if __name__ == "__main__":
    for product, s, variants in report():
        for method, rows in variants.items():
            summary = summarize(rows)
            m = summary["logical_anomalies"]
            print(
                product,
                s,
                method,
                round(m["dice"], 2),
                round(m["mean"], 2),
                m["misses"],
                summary["clean"],
                round(summary["structural_anomalies"]["dice"], 2),
                round(summary["combined"]["dice"], 2),
            )
