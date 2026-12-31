"""Compare simulated shading against ordinary corruptions on empty predictions."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_inventory_results import pose_rows

PARTNERS = {42: 13, 7: 91}
METHODS = tuple(
    f"{training}_{field}_{width}"
    for training in ("plain", "indent", "partner")
    for field in ("net", "texture")
    for width in ("tight", "wide")
) + ("cross_training", "paired", "fallback")


def apply_run(rows, run, offset):
    """Validate a surface experiment and fill four empty prediction columns."""
    limits = run["limits"]
    if (
        len(limits) != 6
        or not all(map(math.isfinite, limits))
        or not run["images"].keys() <= rows.keys()
    ):
        raise ValueError("Invalid surface calibration")
    for key, (total, peaks, options) in run["images"].items():
        t, masks = rows[key]
        if (
            total != t
            or len(peaks) != 6
            or not all(map(math.isfinite, peaks))
            or len(options) != 2
            or not any(options)
        ):
            raise ValueError("Invalid surface record")
        for j, pair in enumerate(options):
            above = any(peaks[k] > limits[k] for k in range(3 * j, 3 * j + 3))
            if above != (pair is not None):
                raise ValueError("Surface threshold mismatch")
            if pair is None:
                continue
            if len(pair) != 2:
                raise ValueError("Missing surface outline")
            last_h = last_a = 0
            for w, (h, a) in enumerate(pair):
                if (
                    type(h) is not int
                    or type(a) is not int
                    or not 0 <= h <= min(t, a)
                    or a > 640**2
                    or not 0 <= h - last_h <= a - last_a
                ):
                    raise ValueError("Invalid nested outlines")
                last_h, last_a = h, a
                if masks[0][1] == 0:
                    masks[offset + 2 * j + w] = [h, a]


def compare(base, plain, indent, partners, seed):
    rows = {k: (t, [m[-1]] * (len(METHODS) + 1)) for k, (t, m) in base.items()}
    if len({r is None for r in (plain, indent, partners)}) > 1:
        raise ValueError("Material eligibility changed")
    if plain is None:
        return rows
    for i, record in enumerate((plain, indent, partners)):
        run = record[str(PARTNERS[seed] if i == 2 else seed)]
        apply_run(rows, run, 1 + 4 * i)
    for _, masks in rows.values():
        # Require both classifiers to flag the photo. Keep the primary outline.
        for j, name in enumerate(("plain_texture_tight", "partner_texture_tight"), -3):
            if masks[1 + METHODS.index(name)][1]:
                masks[j] = masks[1 + METHODS.index("indent_texture_tight")]
        masks[-1] = (
            masks[-2]
            if masks[-2][1]
            else masks[1 + METHODS.index("plain_texture_tight")]
        )
    return rows


def surface_rows(truth, seed, plain, indent, partners):
    prior = json.loads(Path("normal_parts_pose_inventory_results.json").read_text())
    if not plain.keys() == indent.keys() == partners.keys() == truth.keys():
        raise ValueError("Product set changed")
    for p, base in pose_rows(truth, seed, prior):
        yield p, compare(base, plain[p], indent[p], partners[p], seed)


def report(truth, seed, plain, indent, partners):
    return summarize_rows(surface_rows(truth, seed, plain, indent, partners), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    plain = json.loads(Path("normal_parts_surface_indent_plain.json").read_text())
    indent = json.loads(Path("normal_parts_surface_indent_results.json").read_text())
    partners = json.loads(Path("normal_parts_surface_indent_partners.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, plain, indent, partners).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
