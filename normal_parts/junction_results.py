"""Audit attachment localization, the alternative positions and loose material."""

import argparse
import json
from pathlib import Path

import numpy as np

from .color_distance_results import verify_live
from .junction import choose
from .logical_scan_results import summarize
from .loose_strand_results import compare as check_loose
from .patch_balance_results import read
from .strand_results import run as previous
from .verified_pair_results import validate

MODES = ("before", "loose", "junction", "selected", "shifted", "alternate")


def compare(prior, record, loose):
    limits = record["limits"]
    pixels = record["pixels"]
    window = np.asarray(limits["window"])
    envelope = np.asarray(limits["envelope"])
    if (
        type(pixels) is not int
        or pixels != loose["pixels"]
        or limits["gap"] < 0
        or window.shape != (4, 2)
        or not np.isfinite(window).all()
        or not (
            (window[:, 0] >= 0) & (window[:, 0] <= 1) & (abs(window[:, 1]) <= 0.5)
        ).all()
        or envelope.shape != (64,)
        or not np.isfinite(envelope).all()
        or (envelope < 0).any()
        or not all(type(limits[k]) is int for k in ("gap", "margin"))
    ):
        raise ValueError("Invalid normal junction calibration")
    if (
        record["images"].keys() != prior.keys()
        or loose["images"].keys() != prior.keys()
    ):
        raise ValueError("Incomplete junction comparison")
    variants = {k: prior.copy() for k in MODES[:4]}
    for k, (truth, masks) in record["images"].items():
        validate(prior[k], truth)
        if masks.keys() - {"side", "gap"}:
            raise ValueError("Unknown junction proposal")
        for pair in masks.values():
            validate([truth, *pair], prior[k][0])
            if not 0 < pair[1] <= pixels:
                raise ValueError("Invalid junction area")
        extra = loose["images"][k][1]
        for mode, options in (
            ("junction", masks),
            ("loose", extra),
            ("selected", masks | extra),
        ):
            key = choose(prior[k][2], pixels, options)
            if key:
                variants[mode][k] = [truth, *options[key]]
    return variants


def disagreement(a, b):
    """Count alarms present in one fit only. No spatial agreement is inferred."""
    if a.keys() != b.keys():
        raise ValueError("Different evaluation sets")
    result = {}
    for image, (truth, h, p) in a.items():
        validate(a[image], truth)
        validate(b[image], truth)
        group = image.split("/")[0]
        counts = result.setdefault(
            group, {"one_only": 0, "overlap": 0, "predicted": 0, "correct": 0}
        )
        if bool(p) == bool(b[image][2]):
            continue
        _, hit, area = a[image] if p else b[image]
        counts["one_only"] += 1
        counts["overlap"] += int(hit > 0)
        counts["predicted"] += area
        counts["correct"] += hit
    return result


def run(root, live=None, *, disagreements=False, return_rows=False):
    base = previous(root, root / "normal_parts_strand_live.json.xz", return_rows=True)
    records = read(root / "normal_parts_junction_results.json.xz")
    active = read(root / "normal_parts_strand_live.json.xz")
    loose = read(root / "normal_parts_loose_strand.json.xz")
    checks = read(live) if live else None
    if (
        records.keys() != base.keys() | {"123"}
        or any(len(v) != 1 for v in active.values())
        or any(v.keys() != active["42"].keys() for v in records.values())
        or (
            live
            and (
                checks.keys() != base.keys()
                or any(v.keys() != active[s].keys() for s, v in checks.items())
            )
        )
    ):
        raise ValueError("Changed junction coverage")
    result = {}
    for seed, products in base.items():
        pooled = {key: {} for key in MODES}
        result[seed] = {}
        for product, (route, prior) in products.items():
            variants = dict.fromkeys(MODES, prior)
            if product in active[seed]:
                check_loose(prior, loose)
                data = records[seed][product]
                variants = compare(prior, data["normal"], loose)
                variants["shifted"] = compare(prior, data["shifted"], loose)["selected"]
                variants["alternate"] = compare(
                    prior, records["123"][product]["normal"], loose
                )["selected"]
                if live:
                    verify_live(checks[seed][product], route, variants["selected"])
            if return_rows:
                result[seed][product] = route, variants["selected"]
                continue
            if disagreements:
                result[seed][product] = variants["selected"]
                continue
            result[seed][product] = {
                key: summarize(rows) for key, rows in variants.items()
            }
            for name, rows in variants.items():
                pooled[name].update(
                    {k.replace("/", f"/{product}/", 1): v for k, v in rows.items()}
                )
        if disagreements or return_rows:
            continue
        result[seed]["overall"] = {key: summarize(rows) for key, rows in pooled.items()}
    if disagreements:
        a, b = result.values()
        if a.keys() != b.keys():
            raise ValueError("Different products")
        return {p: disagreement(a[p], b[p]) for p in a}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    parser.add_argument("--disagreements", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.live, disagreements=args.disagreements), allow_nan=False
        )
    )
