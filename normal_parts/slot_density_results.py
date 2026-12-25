"""Recount spatial mask variants with every matcher and alarm decision fixed."""

import argparse
import json
from pathlib import Path

from .exposure_results import audit
from .landmark_contrast_results import metrics
from .ray_context import supported
from .verified_pair_results import validate

METHODS = ("original", "learned", "ellipse", "box", "static")


def replace(record, baseline, spatial, count):
    expected = {k: v for k, v in spatial["images"].items() if k in baseline}
    if expected.keys() != record["images"].keys():
        raise ValueError("Different spatial alarms")
    areas = record["areas"]
    if set(areas) != (set(METHODS[1:]) if spatial["fixed"] else set()) or any(
        len(a) != count or not all(type(v) is int and v > 0 for v in a)
        for a in areas.values()
    ):
        raise ValueError("Missing footprint areas")
    rows = {m: baseline.copy() for m in METHODS}
    for key, (t, ids, extra, variants) in record["images"].items():
        if set(variants) != set(METHODS) or [t, *variants["original"]] != expected[key]:
            raise ValueError("Spatial refit failed")
        if (
            len(set(ids)) != len(ids)
            or not set(ids) <= set(range(count))
            or extra < 0
            or not (ids or extra)
        ):
            raise ValueError("Invalid spatial violations")
        for mode, (h, p) in variants.items():
            validate([t, h, p], baseline[key][0])
            if not p or (not ids and [h, p] != variants["original"]):
                raise ValueError("Changed alarm or extra-only mask")
            if mode != "original" and ids:
                sizes = [areas[mode][i] for i in ids]
                if p < max(sizes) or (not extra and p > sum(sizes)):
                    raise ValueError("Impossible union size")
            if not supported(spatial["brier"]):
                if baseline[key] != expected[key]:
                    raise ValueError("Unexpected earlier mask")
                rows[mode][key] = [t, h, p]
    return rows


def run(root, archive):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = load("ray_inventory")
    context = load("ray_context")
    old = load("landmark_contrast")
    exposure = load("exposure")
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in base}
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if data.keys() != base.keys() or any(
        data[s].keys() != b.keys() for s, b in base.items()
    ):
        raise ValueError("Incomplete evaluation")
    out = {}
    for s, products in base.items():
        out[s] = {}
        total = {m: {} for m in METHODS}
        for p, b in products.items():
            _, earlier = audit(exposure[s][p], b, context[s][p], old[s][p])
            rows = replace(
                data[s][p], earlier["augmented_joint"], context[s][p], b["count"]
            )
            out[s][p] = {m: metrics(r) for m, r in rows.items()}
            for mode, r in rows.items():
                total[mode].update({(p, k): v for k, v in r.items()})
        out[s]["overall"] = {m: metrics(r) for m, r in total.items()}
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_slot_density_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
