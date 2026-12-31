"""Recount fresh composition masks against the same selection of historical stages."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

from . import (
    length_alignment_results,
    length_completion_results,
    length_continuity_results,
    length_recovery_results,
    mobile_aperture_results,
    mobile_balance_results,
    mobile_chroma_results,
    mobile_clear_results,
    mobile_expand_results,
    mobile_reflect_results,
    mobile_ridge_results,
    mobile_rim_results,
    mobile_support_results,
    mobile_surround_results,
    texture_dominance_results,
    tint_contrast_results,
    variant_visibility_results,
)
from .live_inventory_check import compare, measure
from .live_scene import fit_scenes
from .material_regions_results import region_rows
from .mixture_shortage_results import read, replace
from .multi_vacancy_results import annotations
from .scene_extent_results import mixture_source
from .variant_detail_results import detail_rows


def historical(truth, seed):
    """Use the benchmark's joint material decision and all stages through print detail."""

    def source(annotations, start):
        regions = read("material_regions")[str(start)]
        mixtures = read("mixture_shortage")[str(start)]
        for product, items in region_rows(annotations, start, regions):
            yield product, replace(items, mixtures[product], 2)

    with lzma.open("normal_parts_variant_detail_results.json.xz") as f:
        records = json.load(f)[str(seed)]
    token = mixture_source.set(source)
    try:
        return dict(detail_rows(truth, seed, records))
    finally:
        mixture_source.reset(token)


def surface_rows(rows, seed):
    for name, module in (
        ("variant_visibility", variant_visibility_results),
        ("mobile_surround", mobile_surround_results),
        ("tint_contrast", tint_contrast_results),
    ):
        with lzma.open(f"normal_parts_{name}_results.json.xz") as f:
            records = json.load(f)[str(seed)]
        if records.keys() != rows.keys():
            raise ValueError("Unexpected surface collections")
        rows = {p: module.extend(items, records[p]) for p, items in rows.items()}
    return rows


def texture_rows(rows, seed):
    ridge = read("mobile_ridge")
    pitch = read("mobile_pitch")
    ends = read("mobile_ends")
    support = read("mobile_support")[str(seed)]
    if any(r.keys() != rows.keys() for r in (ridge, pitch, ends, support)):
        raise ValueError("Unexpected texture collections")
    result = {}
    for product, items in rows.items():
        for records in (ridge, pitch):
            items = mobile_ridge_results.extend(items, records[product])
        record = ends[product]
        selected = None if record is None else record[str(seed)]
        items = mobile_ridge_results.extend(items, selected)
        # Keep the more likely end, not the union of both possible ends.
        for _, masks in items.values():
            masks.pop()
        result[product] = mobile_support_results.extend(items, support[product])
    return result


def radial_rows(rows, seed):
    chroma = read("mobile_chroma")
    counts = read("mobile_counts")[str(seed)]
    balance = read("mobile_balance")
    coating = read("mobile_coating")
    rim = read("mobile_rim")
    faint = read("mobile_faint")
    novelty = read("mobile_novelty")
    archives = (chroma, counts, balance, coating, rim, faint, novelty)
    if any(r.keys() != rows.keys() for r in archives):
        raise ValueError("Unexpected radial collections")
    result = {}
    for product, items in rows.items():

        def select(records, product=product):
            row = records[product]
            return None if row is None else row[str(seed)]

        items = mobile_chroma_results.extend(items, chroma[product], seed)
        items = mobile_balance_results.extend(items, select(balance), counts[product])
        items = mobile_chroma_results.extend(
            items, coating[product], seed, convex=False
        )
        items = mobile_rim_results.extend(items, select(rim))
        items = mobile_ridge_results.extend(items, faint[product])
        result[product] = mobile_ridge_results.extend(items, novelty[product])
    return result


def finish_rows(rows, seed):
    support = read("mobile_support")[str(seed)]
    expansion = read("mobile_expand")
    dominance = read("texture_dominance")
    clear = read("mobile_clear")
    aperture = read("mobile_aperture")
    reflect = read("mobile_reflect")
    if any(
        r.keys() != rows.keys()
        for r in (support, expansion, dominance, clear, aperture, reflect)
    ):
        raise ValueError("Unexpected outline collections")

    def select(row):
        return None if row is None else row[str(seed)]

    result = {}
    for product, items in rows.items():
        items = mobile_expand_results.extend(
            items, select(expansion[product]), support[product]
        )
        items = texture_dominance_results.extend(items, dominance[product])
        items = mobile_clear_results.extend(items, select(clear[product]))
        items = mobile_aperture_results.extend(items, aperture[product], seed)
        result[product] = mobile_reflect_results.extend(items, reflect[product])
    return result


def length_rows(rows, seed):
    completed = read("length_completion")
    recovered = read("length_recovery")
    aligned = read("length_alignment")
    continuity = read("length_continuity")
    result = {}
    for product, records in rows.items():
        initial = length_completion_results.compare(records, completed[product], seed)
        # The first column is the unused earlier fragment control.
        restored = length_recovery_results.compare(
            initial, initial, recovered[product], seed
        )
        refined = length_alignment_results.compare(restored, aligned[product], seed)
        result[product] = length_continuity_results.compare(
            refined, continuity[product]
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(42, 7))
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--without-lengths", action="store_true")
    parser.add_argument("--without-surfaces", action="store_true")
    parser.add_argument("--without-texture", action="store_true")
    parser.add_argument("--without-radial", action="store_true")
    parser.add_argument("--without-outlines", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    scenes = fit_scenes(
        args.roots,
        args.seed,
        lengths=not args.without_lengths,
        surfaces=not args.without_surfaces,
        texture=not args.without_texture,
        radial=not args.without_radial,
        outlines=not args.without_outlines,
    )
    actual = {
        root.name: measure(root, model)
        for root, model in zip(args.roots, scenes, strict=True)
    }
    expected = historical(annotations(args.roots), args.seed)
    if not args.without_surfaces:
        expected = surface_rows(expected, args.seed)
    if not args.without_texture:
        expected = texture_rows(expected, args.seed)
    if not args.without_radial:
        expected = radial_rows(expected, args.seed)
    if not args.without_outlines:
        expected = finish_rows(expected, args.seed)
    if not args.without_lengths:
        expected = length_rows(expected, args.seed)
    print(json.dumps(compare(actual, expected, "composition"), allow_nan=False))
