"""Audit color fallback alternatives across all five product routes."""

import argparse
import json
from pathlib import Path

from .fine_surface_results import evaluate, rotated
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate

FACTORS = ("quarter", "half", "full")


def baselines(root):
    base = read(root / "normal_parts_registered_live.json.xz")
    details = read(root / "normal_parts_stable_detail_live.json.xz")
    erasure = read(root / "normal_parts_erasure_live.json.xz")
    turns = read(root / "normal_parts_role_rotation_results.json.xz")
    axial = read(root / "normal_parts_axial_detail_results.json.xz")
    counts = read(root / "normal_parts_recolored_parts_results.json.xz")
    gated = read(root / "normal_parts_underweight_results.json.xz")
    body = json.loads((root / "normal_parts_body_refit_results.json").read_text())
    for s, products in base.items():
        for p, record in products.items():
            prior = rotated(record, turns[s])
            without = prior
            if record["route"] == "material":
                prior = without = details[s]["images"]
            if record["route"] == "repeated":
                prior = erasure[s]["images"].copy()
                without = prior.copy()
                for k, (t, options) in axial[s]["images"].items():
                    validate(prior[k], t)
                    if "core_1.0" in options and not counts[s]["images"][k][1][1]:
                        prior[k] = without[k] = [t, *options["core_1.0"]]
                    elif not body[s][p]["images"][k][2]:
                        without[k] = [
                            t,
                            *gated[s]["images"][k][1].get("positive", [0, 0]),
                        ]
            yield s, p, record["route"], prior, without


def alternatives(prior, without, wide, core):
    if core["limits"] != wide["limits"] or core["images"].keys() != prior.keys():
        raise ValueError("Inconsistent calibration or coverage")
    variants = evaluate(prior, wide)
    variants["no_patch"] = without
    for name in FACTORS:
        variants[name] = prior.copy()
        variants["replace_" + name] = without.copy()
    for k, (t, maps) in core["images"].items():
        validate(prior[k], t)
        validate(without[k], t)
        if not maps.keys() <= set(FACTORS):
            raise ValueError("Unknown color extent")
        a, b = wide["images"][k][1].get("1.0", [0, 0])
        for name in FACTORS:
            h, p = maps.get(name, [0, 0])
            validate([t, h, p], t)
            if not 0 <= a - h <= b - p:
                raise ValueError("Color core escaped the original region")
            a, b = h, p
            if p and not prior[k][2]:
                variants[name][k] = [t, h, p]
            if p and not without[k][2]:
                variants["replace_" + name][k] = [t, h, p]
    return variants


def verify_live(record, route, expected):
    if record != {"route": route, "images": expected}:
        changed = [k for k in expected if record["images"].get(k) != expected[k]]
        raise ValueError(
            f"Integrated routing or counts differ on {len(changed)} images: {changed[:5]}"
        )


def run(root, archive, core=None, live=None):
    rows = list(baselines(root))
    products = {p for _, p, _, _, _ in rows}
    data = (
        {
            p: {
                "wide": read(archive / f"{p}.json.xz"),
                "core": read(core / f"{p}.json.xz"),
            }
            for p in sorted(products)
        }
        if archive.is_dir()
        else read(archive)
    )
    if products != data.keys():
        raise ValueError("Incomplete product coverage")
    reports = {}
    pooled = {}
    refits = read(live) if live else None
    if live and (
        set(refits) != {s for s, *_ in rows}
        or any(v.keys() != products for v in refits.values())
    ):
        raise ValueError("Incomplete refits")
    for s, p, route, prior, without in rows:
        options = alternatives(prior, without, **data[p])
        options["selected"] = (
            options["replace_quarter"] if route == "repeated" else prior
        )
        if live:
            verify_live(refits[s][p], route, options["selected"])
        reports.setdefault(s, {})[p] = {m: summarize(v) for m, v in options.items()}
        for name, v in options.items():
            pooled.setdefault(s, {}).setdefault(name, {}).update(
                {k.replace("/", f"/{p}/", 1): c for k, c in v.items()}
            )
    for s, options in pooled.items():
        reports[s]["overall"] = {m: summarize(v) for m, v in options.items()}
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_color_distance_results.json.xz"),
    )
    parser.add_argument("--core", type=Path)
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, args.core, args.live),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
