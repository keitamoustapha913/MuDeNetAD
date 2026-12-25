"""Measure the benefit and false alarms of inspecting otherwise empty masks."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .logical_scan_results import summarize
from .material_exchange_results import compare
from .material_guard_results import replay
from .verified_pair_results import validate


def add_patches(prior, data):
    if data["images"].keys() != prior.keys():
        raise ValueError("Incomplete patch evaluation")
    limits = data["limits"]
    if (
        set(limits) != {"0.9", "0.98", "1.0"}
        or not all(map(math.isfinite, limits.values()))
        or not limits["0.9"] <= limits["0.98"] <= limits["1.0"]
    ):
        raise ValueError("Invalid normal thresholds")
    results = {q: prior.copy() for q in limits}
    for key, (t, maps) in data["images"].items():
        validate(prior[key], t)
        if not maps.keys() <= limits.keys():
            raise ValueError("Uncalibrated patch map")
        for q, pair in maps.items():
            validate([t, *pair], t)
            if not prior[key][2]:
                results[q][key] = [t, *pair]
    return results


def references(root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = load("body_refit")
    exchange = load("material_exchange")
    guard = load("material_guard")
    out = {}
    for s, products in base.items():
        out[s] = {}
        for name, record in products.items():
            prior = record["images"]
            if record["route"] == "material":
                before = compare(prior, exchange[s])["calibrated_union"]
                prior = replay(prior, before, guard[s])["supported"]
            out[s][name] = prior
    return out


def run(root, archive):
    base = references(root)
    if archive.is_dir():
        data = {
            s: {
                p: {
                    m: json.loads(f.read_text())
                    for m in ("global", "local")
                    if (f := archive / f"{s}-{p}-{m}.json").exists()
                }
                for p in products
            }
            for s, products in base.items()
        }
    else:
        with (
            lzma.open(archive, "rt")
            if archive.suffix == ".xz"
            else archive.open() as stream
        ):
            data = json.load(stream)
    if data.keys() != base.keys():
        raise ValueError("Missing seed")
    results = {}
    for s, products in base.items():
        if data[s].keys() != products.keys():
            raise ValueError("Missing product")
        results[s] = {}
        pooled = {}
        for name, prior in products.items():
            variants = data[s][name]
            if set(variants) != {"global", "local"}:
                raise ValueError("Missing comparison")
            masks = {"before": prior}
            for mode, record in variants.items():
                for q, rows in add_patches(prior, record).items():
                    masks[mode + q] = rows
            results[s][name] = {m: summarize(rows) for m, rows in masks.items()}
            for m, rows in masks.items():
                pooled.setdefault(m, {}).update(
                    {k.replace("/", f"/{name}/", 1): v for k, v in rows.items()}
                )
        results[s]["overall"] = {m: summarize(rows) for m, rows in pooled.items()}
    return data if archive.is_dir() else results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_patch_compatibility_results.json.xz"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
