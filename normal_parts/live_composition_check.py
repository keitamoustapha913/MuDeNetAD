"""Recount fresh composition masks against the same selection of historical stages."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(42, 7))
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    scenes = fit_scenes(args.roots, args.seed)
    actual = {
        root.name: measure(root, model)
        for root, model in zip(args.roots, scenes, strict=True)
    }
    expected = historical(annotations(args.roots), args.seed)
    print(json.dumps(compare(actual, expected, "composition"), allow_nan=False))
