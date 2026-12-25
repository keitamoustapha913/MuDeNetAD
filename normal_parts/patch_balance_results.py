"""Audit color controls against the original shifted-context patch predictions."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .logical_scan_results import summarize
from .patch_compatibility_results import references
from .verified_pair_results import validate

MODES = ("raw", "balanced", "both", "stable", "core")


def compare(prior, control, data):
    if (
        data["images"].keys() != prior.keys()
        or control["images"].keys() != prior.keys()
    ):
        raise ValueError("Missing photograph")
    limits = data["limits"]
    if (
        set(limits) != set(MODES[:3])
        or not all(map(math.isfinite, limits.values()))
        or limits["raw"] != control["limits"]["0.98"]
    ):
        raise ValueError("Mismatched calibration")
    ref = data["reference"]
    if len(ref) != 2 or any(
        len(row) != 3 or not all(0 <= v <= 255 for v in row) for row in ref
    ):
        raise ValueError("Invalid normal color reference")
    out = {m: prior.copy() for m in MODES}
    for key, (t, maps) in data["images"].items():
        validate(prior[key], t)
        old_t, old_maps = control["images"][key]
        if old_t != t or maps.get("raw") != old_maps.get("0.98"):
            raise ValueError("Different raw prediction")
        if not maps.keys() <= out.keys():
            raise ValueError("Unknown method")
        for mode, pair in maps.items():
            validate([t, *pair], t)
            if not prior[key][2]:
                out[mode][key] = [t, *pair]
        # Both growth policies start at exactly the same peaks. Nested masks
        # can lose at most one hit for each removed prediction pixel.
        if ("stable" in maps) != ("core" in maps):
            raise ValueError("Missing mask for a confirmed peak")
        relations = [("stable", "raw")]
        if limits["raw"] >= 0:
            relations.append(("core", "stable"))
        for child, parent in relations:
            a, b = maps.get(child, (0, 0))
            h, p = maps.get(parent, (0, 0))
            if not 0 <= h - a <= p - b:
                raise ValueError("Inconsistent nested masks")
    return {"before": prior, **out}


def read(path):
    with lzma.open(path, "rt") as f:
        return json.load(f)


def run(root, archive):
    base = references(root)
    control = read(root / "normal_parts_patch_compatibility_results.json.xz")
    data = (
        {
            s: {p: read(archive / f"{s}-{p}.json.xz") for p in products}
            for s, products in base.items()
        }
        if archive.is_dir()
        else read(archive)
    )
    if base.keys() != data.keys() or any(
        base[s].keys() != data[s].keys() for s in base
    ):
        raise ValueError("Incomplete fits")
    reports = {}
    for s, products in base.items():
        reports[s] = {}
        total = {}
        for p, prior in products.items():
            results = compare(prior, control[s][p]["local"], data[s][p])
            reports[s][p] = {m: summarize(rows) for m, rows in results.items()}
            for m, rows in results.items():
                total.setdefault(m, {}).update(
                    {k.replace("/", f"/{p}/", 1): v for k, v in rows.items()}
                )
        reports[s]["overall"] = {m: summarize(rows) for m, rows in total.items()}
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_patch_balance_results.json.xz"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
