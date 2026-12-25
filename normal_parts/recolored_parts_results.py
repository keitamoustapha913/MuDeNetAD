"""Audit surplus segmentation against registered per-image counts."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .recolored_parts import limit_for
from .verified_pair_results import validate

METHODS = ("remaining", "largest", "neural", "part")
FACTORS = (1, 1.25, 1.5, 2)


def evaluate(prior, data):
    if data["images"].keys() != prior.keys():
        raise ValueError("Incomplete coverage")
    limits = data["limits"]
    if (
        len(limits) != 3
        or not all(map(math.isfinite, limits))
        or sorted(limits) != limits
    ):
        raise ValueError("Invalid normal calibration")
    variants = {f"{m}_{f}": prior.copy() for f in FACTORS for m in METHODS}
    variants["before"] = prior
    for k, (t, original, actual, event) in data["images"].items():
        validate(prior[k], t)
        validate([t, *original], t)
        validate([t, *actual], t)
        if original[1] and [t, *original] != prior[k]:
            raise ValueError("Different count or divider prediction")
        if event is None:
            if original != actual:
                raise ValueError("Changed without surplus evidence")
            continue
        first, second, options = event
        if not all(map(math.isfinite, (first, second))) or second > first + 1e-5:
            raise ValueError("Invalid match scores")
        if (
            options.keys() != set(METHODS) | {"original"}
            or options["original"] != original
            or not original[1]
        ):
            raise ValueError("Missing or different surplus")
        for m, parent in (
            ("remaining", "original"),
            ("largest", "remaining"),
            ("neural", "remaining"),
            ("part", "neural"),
        ):
            h, p = options[m]
            validate([t, h, p], t)
            a, b = options[parent]
            if not 0 <= a - h <= b - p:
                raise ValueError("Region grew outside parent")
            for f in FACTORS:
                if p and first >= limit_for(limits, f) > second:
                    variants[f"{m}_{f}"][k] = [t, h, p]
        if variants["part_1.5"][k] != [t, *actual]:
            raise ValueError("Integrated decision differs")
    return {
        m: dict(summarize(rows), changed=[k for k in rows if rows[k] != prior[k]])
        for m, rows in variants.items()
    }


def run(root, archive):
    base = read(root / "normal_parts_registered_live.json.xz")
    data = (
        {s: read(archive / f"{s}.json.xz") for s in base}
        if archive.is_dir()
        else read(archive)
    )
    if base.keys() != data.keys():
        raise ValueError("Missing fit")
    reports = {}
    for s, products in base.items():
        (prior,) = [v["images"] for v in products.values() if v["route"] == "repeated"]
        reports[s] = evaluate(prior, data[s])
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_recolored_parts_results.json.xz"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
