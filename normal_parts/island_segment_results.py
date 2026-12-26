"""Audit neural surplus masks against the same baseline as spatial assignment."""

import argparse
import json
from pathlib import Path

from .color_distance_results import verify_live
from .component_inspector_results import run as previous
from .island_segment import prefer_segment
from .island_surplus_results import compare as spatial
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate

MODES = ("soft", "middle", "strong")


def compare(prior, record):
    if record["limits"].keys() != set(MODES) or not all(
        type(v) is int and v >= 0 for v in record["limits"].values()
    ):
        raise ValueError("Invalid normal area limits")
    if prior.keys() != record["images"].keys():
        raise ValueError("Incomplete evaluation")
    rows = {k: prior.copy() for k in MODES}
    rows["before"] = prior
    for image, (truth, proposals) in record["images"].items():
        validate(prior[image], truth)
        for key, pair in proposals.items():
            validate([truth, *pair], truth)
            if key == "core":
                h, p = pair
                if not p:
                    raise ValueError("Empty core")
                for parent in ("soft", "strong"):
                    a, b = proposals.get(parent, [0, 0])
                    if not 0 <= a - h <= b - p:
                        raise ValueError("Core outside prediction")
                continue
            if key not in MODES or pair[1] <= record["limits"][key]:
                raise ValueError("Uncalibrated detection")
            rows[key][image] = [truth, *pair]
    return rows


def combine(prior, shape, record):
    variants = compare(prior, record)
    shaped = spatial(prior, shape)["cascade_shape"]
    variants["spatial"] = shaped
    selected = shaped.copy()
    variants["selected"] = selected
    variants["image_agreement"] = shaped.copy()
    for image, (truth, proposals) in record["images"].items():
        if "cascade_shape" in shape["images"][image][1] or "soft" not in proposals:
            continue
        if "strong" in proposals and prefer_segment(
            prior[image][2],
            proposals["soft"][1],
            proposals["soft"][1],
            max(record["limits"].values()),
        ):
            variants["image_agreement"][image] = variants["soft"][image]
        if prefer_segment(
            prior[image][2],
            proposals["soft"][1],
            proposals.get("core", [0, 0])[1],
            max(record["limits"].values()),
        ):
            selected[image] = variants["soft"][image]
    return variants


def run(root, archive, live=None, *, alternate=None, return_rows=False):
    base = previous(
        root, root / "normal_parts_component_live.json.xz", return_rows=True
    )
    layout = read(root / "normal_parts_island_surplus_results.json.xz")
    active = {p for p, v in layout.items() if v["layout"] is not None}
    records = (
        {s: {p: read(archive / f"{p}-{s}.json.xz") for p in active} for s in base}
        if archive.is_dir()
        else read(archive)
    )
    if (
        not active
        or base.keys() != records.keys()
        or any(v.keys() != active for v in records.values())
    ):
        raise ValueError("Changed evaluation coverage")
    if any(products.keys() != layout.keys() for products in base.values()):
        raise ValueError("Incomplete discovery records")
    if alternate:
        if live or archive.is_dir():
            raise ValueError(
                "Alternate segmentation is a replay against stored baseline fits"
            )
        override = read(alternate)
        if override.keys() != active:
            raise ValueError("Changed alternate segmentation coverage")
        records = dict.fromkeys(base, override)
    checks = read(live) if live else None
    if live and (
        checks.keys() != base.keys() or any(v.keys() != active for v in checks.values())
    ):
        raise ValueError("Incomplete active fits")
    results = {}
    for s, products in base.items():
        results[s] = {}
        pooled = {}
        for p, (route, prior) in products.items():
            if p in active:
                variants = combine(prior, layout[p], records[s][p])
                if live:
                    verify_live(checks[s][p], route, variants["selected"])
            else:
                if layout[p] != {"layout": None}:
                    raise ValueError("Unexpected inactive record")
                variants = {
                    k: prior
                    for k in (
                        *MODES,
                        "before",
                        "spatial",
                        "selected",
                        "image_agreement",
                    )
                }
            if return_rows:
                results[s][p] = route, variants["selected"]
                continue
            results[s][p] = {name: summarize(rows) for name, rows in variants.items()}
            for name, rows in variants.items():
                pooled.setdefault(name, {}).update(
                    {k.replace("/", f"/{p}/", 1): v for k, v in rows.items()}
                )
        if return_rows:
            continue
        results[s]["overall"] = {name: summarize(rows) for name, rows in pooled.items()}
    return records if archive.is_dir() else results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path("normal_parts_island_segment_results.json.xz"),
    )
    parser.add_argument("--live", type=Path)
    parser.add_argument(
        "--alternate",
        type=Path,
        help="Use one independently trained segmenter with both previous detector seeds",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, args.live, alternate=args.alternate),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
