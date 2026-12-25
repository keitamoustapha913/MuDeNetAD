"""Verify all contour controls against the independent pair fit."""

import argparse
import json
import lzma
from pathlib import Path

from .logical_scan_results import summarize
from .verified_pair_results import validate
from .verified_pair_results import verify as pair_counts

METHODS = ("prior", "loose", "balanced", "tight", "grow", "trim", "combined")


def audit(rows, base):
    if rows.keys() != base.keys():
        raise ValueError("Different image set")
    for key, masks in rows.items():
        if masks.keys() != set(METHODS) or masks["prior"] != base[key]:
            raise ValueError("Different input or missing control")
        for counts in masks.values():
            validate(counts, base[key][0])
        for sub, whole in (
            ("tight", "balanced"),
            ("balanced", "loose"),
            ("loose", "grow"),
            ("prior", "grow"),
            ("trim", "prior"),
        ):
            _, h, p = masks[sub]
            _, u, v = masks[whole]
            if h > u or p - h > v - u:
                raise ValueError("Invalid contour nesting")
        if masks["combined"] not in (masks["trim"], masks["grow"]):
            raise ValueError("Invalid combined decision")
        if masks["trim"] != masks["prior"] and masks["combined"] != masks["trim"]:
            raise ValueError("Ignored contrast correction")
        if not base[key][2] and masks["grow"][2]:
            raise ValueError("Unexpected empty-mask growth")
    return {m: summarize({key: v[m] for key, v in rows.items()}) for m in METHODS}


def previous(root):
    archive = json.loads((root / "normal_parts_verified_pair_results.json").read_text())
    return pair_counts(archive, root), {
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
                    raise ValueError("Different contour metrics")
                base[product][seed] = {
                    k: v["combined"] for k, v in run["images"].items()
                }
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
