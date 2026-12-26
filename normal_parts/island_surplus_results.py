"""Measure multi-scale assignment of extra components against verified shared masks."""

import argparse
import json
import math
from pathlib import Path

from .color_distance_results import verify_live
from .component_inspector_results import run as previous
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate

SCALES = ("normal", "half", "third")
MODES = SCALES + tuple(
    k + "_" + suffix
    for k in ("normal", "half", "cascade")
    for suffix in ("box", "shape")
)


def compare(prior, data):
    results = {name: prior.copy() for name in MODES}
    results["before"] = prior
    if data == {"layout": None}:
        return results
    level, radius, count = data["layout"]
    limits = data["limits"]
    if (
        not 0 <= level <= 255
        or radius < 1
        or count < 2
        or limits.keys() != set(SCALES) | {"aspect"}
        or not 0 < limits["aspect"] <= 1
        or any(not math.isfinite(v) or v < 0 for v in limits.values())
    ):
        raise ValueError("Invalid normal calibration")
    if prior.keys() != data["images"].keys():
        raise ValueError("Missing or unexpected images")
    for image, (truth, proposals) in data["images"].items():
        validate(prior[image], truth)
        for key, pair in proposals.items():
            validate([truth, *pair], truth)
            if key not in MODES or pair[1] == 0:
                raise ValueError("Invalid region")
            results[key][image] = [truth, *pair]
        for suffix in ("box", "shape"):
            expected = proposals.get(
                "normal_" + suffix, proposals.get("half_" + suffix)
            )
            if proposals.get("cascade_" + suffix) != expected:
                raise ValueError("Scale selection mismatch")
        for key in ("normal", "half"):
            for inner, outer in ((key + "_shape", key + "_box"), (key + "_box", key)):
                h, p = proposals.get(inner, [0, 0])
                a, b = proposals.get(outer, [0, 0])
                if not 0 <= a - h <= b - p:
                    raise ValueError("Broken mask containment")
    return results


def run(root, archive, live=None):
    base = previous(
        root, root / "normal_parts_component_live.json.xz", return_rows=True
    )
    records = (
        {p: read(archive / f"{p}.json.xz") for p in next(iter(base.values()))}
        if archive.is_dir()
        else read(archive)
    )
    checks = read(live) if live else None
    if live:
        active = {p for p, v in records.items() if v["layout"] is not None}
        if (
            not active
            or checks.keys() != base.keys()
            or any(v.keys() != active for v in checks.values())
        ):
            raise ValueError("Incomplete integrated refits")
    results = {}
    for s, products in base.items():
        if products.keys() != records.keys():
            raise ValueError("Changed product coverage")
        results[s] = {}
        pooled = {}
        for p, (route, prior) in products.items():
            variants = compare(prior, records[p])
            if live and p in active:
                verify_live(checks[s][p], route, variants["cascade_shape"])
            results[s][p] = {k: summarize(v) for k, v in variants.items()}
            for name, v in variants.items():
                pooled.setdefault(name, {}).update(
                    {k.replace("/", f"/{p}/", 1): c for k, c in v.items()}
                )
        results[s]["overall"] = {k: summarize(v) for k, v in pooled.items()}
    return records if archive.is_dir() else results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path("normal_parts_island_surplus_results.json.xz"),
    )
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, args.live),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
