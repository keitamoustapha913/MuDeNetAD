"""Verify all color and gap controls against the independent contour fit."""

import argparse
import json
import lzma
from pathlib import Path

from .contour_context_results import verify as contour_counts
from .logical_scan_results import summarize
from .verified_pair_results import validate

METHODS = (
    "prior",
    "raw",
    "scaled",
    "joint",
    "grow7",
    "trim",
    "shape",
    "supported",
    "full",
)


def audit(rows, base):
    if rows.keys() != base.keys():
        raise ValueError("Different image set")
    for key, masks in rows.items():
        prior = base[key]
        if masks.keys() != set(METHODS) or masks["prior"] != prior:
            raise ValueError("Different input or missing control")
        for counts in masks.values():
            validate(counts, prior[0])
        if prior[2]:
            if any(masks[k] != prior for k in ("raw", "scaled", "joint", "grow7")):
                raise ValueError("Replaced a nonempty prediction")
            if masks["shape"] != masks["trim"]:
                raise ValueError("Different trim decision")
        else:
            if masks["joint"][2] and (
                masks["joint"] != masks["scaled"] or not masks["raw"][2]
            ):
                raise ValueError("Unconfirmed gap")
            if masks["shape"] != masks["grow7"] or masks["full"] != masks["shape"]:
                raise ValueError("Invalid gap fallback")
        for sub, whole in (("trim", "prior"), ("joint", "grow7")):
            _, h, p = masks[sub]
            _, u, v = masks[whole]
            if h > u or p - h > v - u or bool(p) != bool(v):
                raise ValueError("Invalid region nesting")
        if masks["supported"] != masks["shape"] and masks["supported"][2]:
            raise ValueError("Invalid color rejection")
    return {m: summarize({key: v[m] for key, v in rows.items()}) for m in METHODS}


def previous(root):
    archive = json.loads(
        (root / "normal_parts_contour_context_results.json").read_text()
    )
    return contour_counts(archive, root), {
        p for p, r in archive.items() if "images" in next(iter(r.values()))
    }


def collect(directory, root):
    base, mobile = previous(root)
    result = {}
    for product, pairs in base.items():
        result[product] = {}
        for seed, rows in pairs.items():
            with lzma.open(directory / f"{product}_{seed}.xz", "rt") as stream:
                actual = json.load(stream)
            if product in mobile:
                result[product][seed] = {
                    "images": actual,
                    "controls": audit(actual, rows),
                }
            else:
                if actual != {k: {"prior": v} for k, v in rows.items()}:
                    raise ValueError(f"Different unchanged counts at {product}/{seed}")
                result[product][seed] = {"size": len(rows), "report": summarize(rows)}
    return result


def verify(archive, root):
    base, mobile = previous(root)
    if base.keys() != archive.keys():
        raise ValueError("Different products")
    for product, pairs in archive.items():
        if pairs.keys() != base[product].keys():
            raise ValueError("Different seeds")
        for seed, run in pairs.items():
            rows = base[product][seed]
            if product in mobile:
                if audit(run["images"], rows) != run["controls"]:
                    raise ValueError("Different evidence metrics")
                base[product][seed] = {k: v["full"] for k, v in run["images"].items()}
            elif run != {"size": len(rows), "report": summarize(rows)}:
                raise ValueError("Different unchanged report")
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    archive = collect(args.directory, args.root)
    verify(archive, args.root)
    print(json.dumps(archive, separators=(",", ":"), allow_nan=False))
