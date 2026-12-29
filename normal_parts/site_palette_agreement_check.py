"""Replay a common review only where the inventory produced no pixels."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .five_product_audit import audit
from .site_inventory_audit import SOURCES, load
from .site_palette_agreement import Agreement, confirmed_region
from .site_pooled_patch_check import images


def review_controls(model, image, *, spatial_only=False):
    local, neural = model.responses(model.reference, model.network, image)
    context = local.max() > model.local_limit
    learned = neural.max() > model.neural_limit
    joint = confirmed_region(
        local,
        model.local_limit,
        neural,
        -np.inf if spatial_only else model.neural_limit,
    )
    return joint, np.array([context, learned, context and learned, joint.any()])


def check(roots, *, spatial_only=False, chroma_field=False):
    if (
        len(roots) != len(SOURCES)
        or {r.name for r in roots} != set(SOURCES)
        or len({r.resolve() for r in roots}) != len(roots)
    ):
        raise ValueError("Provide each distinct collection exactly once")
    archives = SOURCES.copy()
    if chroma_field:
        archives["breakfast_box"] = "site_chroma_field_counts.csv"
    sources = {42: {}, 7: {}}
    results = {42: {}, 7: {}}

    def healthy(root, split):
        return list(images(sorted((root / split / "good").glob("*.png"))))

    for root in roots:
        train = healthy(root, "train")
        for seed, source in sources.items():
            source[root] = Agreement.source(train, seed)
        print("prepared", root.name, flush=True)
    for root in roots:
        runs = load(Path(__file__).resolve().parents[1] / archives[root.name])
        train = healthy(root, "train")
        validation = healthy(root, "validation")
        for seed, source in sources.items():
            model = Agreement.learn(train, validation, source, root, seed)
            results[seed][root.name] = runs[seed].copy()
            checked = 0
            alarms = np.zeros(4, dtype=int)
            for key, (area, _, predicted) in runs[seed].items():
                if predicted:
                    continue
                checked += 1
                group, stem = key.split("/")
                path = root / "test" / group / (stem + ".png")
                image = read(path, 320)
                region, controls = review_controls(
                    model, image, spatial_only=spatial_only
                )
                if group == "good":
                    alarms += controls
                if region.any():
                    shape = read(path).shape[:2]
                    mask = (
                        cv.resize(
                            region.astype(np.uint8),
                            shape[::-1],
                            interpolation=cv.INTER_NEAREST,
                        )
                        > 0
                    )
                    truth = (
                        load_mask(root, group, path, shape)
                        if group != "good"
                        else np.zeros(shape, bool)
                    )
                    if truth.sum() != area:
                        raise ValueError(key)
                    results[seed][root.name][key] = (
                        area,
                        int((mask & truth).sum()),
                        int(mask.sum()),
                    )
                    print(
                        "change",
                        root.name,
                        seed,
                        key,
                        int(mask.sum()),
                        area,
                        int((mask & truth).sum()),
                        flush=True,
                    )
            print(
                "checked",
                root.name,
                seed,
                checked,
                model.local_limit,
                model.neural_limit,
                alarms.tolist(),
                flush=True,
            )

    for seed, rows in results.items():
        for product, group, metrics in audit(rows):
            print("reviewed", seed, product, group, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument(
        "--chroma-field",
        action="store_true",
        help="Review the spatial color inventory replay",
    )
    parser.add_argument("--spatial-only", action="store_true")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = parser.parse_args()
    check(args.roots, spatial_only=args.spatial_only, chroma_field=args.chroma_field)
