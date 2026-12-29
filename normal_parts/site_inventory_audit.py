"""Audit the shared inventory's per-photo records against original annotations."""

import argparse
import csv
from pathlib import Path

import cv2 as cv

from .five_product_audit import audit
from .site_audit import check

SOURCES = {
    "juice_bottle": "site_variant_spread_counts.csv",
    "breakfast_box": "site_dark_fraction_counts.csv",
    "screw_bag": "site_arc_review_counts.csv",
    "pushpins": "site_color_fringe_counts.csv",
    "splicing_connectors": "site_wire_profile_counts.csv",
}
HEADER = ["seed", "group", "image", "predicted", "annotated", "overlap"]


def load(path):
    runs = {42: {}, 7: {}}
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError(f"Unexpected columns in {path}")
        for seed, group, image, predicted, annotated, overlap in reader:
            key = f"{group}/{image}"
            n = int(seed)
            if n not in runs or key in runs[n]:
                raise ValueError(
                    f"Unexpected or duplicate record {seed} {key} in {path}"
                )
            runs[n][key] = (int(annotated), int(overlap), int(predicted))
    if runs[42].keys() != runs[7].keys():
        raise ValueError(f"Seed photo sets differ in {path}")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument(
        "--link-edit",
        action="store_true",
        help="Include the learned connector support refinement",
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--cut-extent", action="store_true", help="Audit learned cut outline selection"
    )
    options.add_argument(
        "--radial-cut", action="store_true", help="Audit the selected radial cut replay"
    )
    options.add_argument(
        "--relief", action="store_true", help="Audit the moving surface relief replay"
    )
    options.add_argument(
        "--chroma-field",
        action="store_true",
        help="Audit the learned spatial color replay",
    )
    options.add_argument(
        "--counts-dir",
        type=Path,
        help="Use fresh product CSVs instead of the archived experiments",
    )
    args = parser.parse_args()
    if args.link_edit and args.counts_dir:
        parser.error(
            "--link-edit selects archived counts and cannot be combined with --counts-dir"
        )
    cv.setNumThreads(1)
    data = {42: ({}, None), 7: ({}, None)}
    sources = SOURCES.copy()
    if args.chroma_field:
        sources["breakfast_box"] = "site_chroma_field_counts.csv"
    if args.relief:
        sources["breakfast_box"] = "site_relief_counts.csv"
    if args.radial_cut:
        sources["breakfast_box"] = "site_radial_cut_counts.csv"
    if args.cut_extent:
        sources["breakfast_box"] = "site_cut_extent_counts.csv"
    if args.link_edit:
        sources["splicing_connectors"] = "site_link_edit_counts.csv"
    for product, source in sources.items():
        path = (
            args.counts_dir / f"{product}.csv"
            if args.counts_dir
            else Path(__file__).resolve().parents[1] / source
        )
        for seed, rows in load(path).items():
            data[seed][0][product] = rows
    check(data, args.roots)
    for seed, (products, _) in data.items():
        for name, group, (pooled, mean, misses, alarms, _) in audit(products):
            if name == "all":
                print(
                    seed,
                    group,
                    f"pooled {pooled:.4f} mean {mean:.4f} misses {misses} healthy alarms {alarms}",
                )


if __name__ == "__main__":
    main()
