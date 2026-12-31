"""Measure edge positions on held healthy trays and isolated missing-divider masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from divider_edges import EdgeReview, bounds, fit_edges, outline, with_width
from divider_motion import DividerReview, fit_mixture, strips
from localization_metrics import load_mask
from normal_parts import grid_fragment, grid_instances
from normal_parts import site_divider_context as context
from normal_parts.data import load_normals, read
from normal_parts.live_grid import restore, shrink
from normal_parts.logical_scan_check import count
from normal_parts.role_vacancy_check import GROUPS
from normal_parts.scene_orientation import SceneOrientation


def held_error(training, views, levels, candidates, weight, alpha):
    fixed = np.median(bounds(training, levels), axis=0)
    width = np.median(np.diff(bounds(training, levels), axis=-1), axis=0)
    targets = bounds(views, levels)
    records = []
    for j in range(len(levels)):
        weak = np.arange(len(levels)) == j
        pairs = np.array([candidates(view, weak) for view in views])
        blend = pairs[:, 0] + weight * (pairs[:, 1] - pairs[:, 0])
        adjusted = with_width(blend, width[weak], alpha)
        predicted = np.stack(
            [
                np.broadcast_to(fixed[weak], blend.shape),
                pairs[:, 0],
                pairs[:, 1],
                blend,
                adjusted,
                np.roll(adjusted, 1, axis=0),
            ]
        )
        delta = predicted - targets[None, :, weak]
        records.append(
            np.stack(
                [
                    np.abs(delta).mean((1, 2, 3, 4)),
                    np.abs(np.diff(delta, axis=-1)).mean((1, 2, 3, 4)),
                ]
            )
        )
    return np.mean(records, 0).tolist()


def check(root, seed, train, valid, areas):
    fitted = grid_instances.fit(
        np.stack([shrink(im) for im in train]),
        np.stack([shrink(im) for im in valid]),
        seed,
    )
    if fitted is None:
        return None
    infer, cfg = fitted
    axes = [np.array(a) for a in cfg["axes"]]
    regions = list(strips(axes))
    training = np.stack([context.profiles(im, regions) for im in train])
    held = np.stack([context.profiles(im, regions) for im in valid])
    decode, weight, candidates, levels, alpha = fit_edges(training, held[::2], seed)
    model = EdgeReview(axes, cfg["limits"][2], regions, decode)
    prior = DividerReview(
        axes, model.limit, regions, fit_mixture(training, held[::2], seed)[0]
    )
    align = SceneOrientation.fit(train)
    rows = {}
    seen = set()
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            key = group + "/" + path.stem
            seen.add(key)
            image, turn = align.align(read(path))
            weak, coarse = model.locate(image)
            if not weak.any() or int(coarse.sum()) != areas[key]:
                continue
            original = restore(infer(shrink(image))[-1], image.shape[:2])
            if turn or not np.array_equal(original, coarse):
                raise ValueError(f"Requires full scene verification for {key}")
            inputs = context.profiles(image, regions)
            separate = [
                outline(coarse.shape, regions, weak, edges)
                for edges in candidates(inputs, weak)
            ]
            masks = [
                original,
                prior.predict(image, original),
                *separate,
                model.predict(image, original),
            ]
            truth = (
                load_mask(root, group, path, coarse.shape)
                if group != "good"
                else np.zeros_like(coarse)
            )
            rows[key] = [count(mask, truth) for mask in masks]
    if seen != areas.keys():
        raise ValueError("Incomplete photograph set")
    return {
        "weight": weight,
        "width_weight": alpha,
        "errors": held_error(training, held[1::2], levels, candidates, weight, alpha),
        "images": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    areas = json.loads(Path("material_boundary_areas.json").read_text())
    for root in args.roots:
        if grid_fragment.grid_loader(root, None, None) is None:
            print(root.name, "no grid", flush=True)
            continue
        train = load_normals(root / "train/good")
        valid = load_normals(root / "validation/good")
        for seed in (42, 7):
            print(
                root.name,
                seed,
                json.dumps(
                    check(root, seed, train, valid, areas[str(seed)][root.name])
                ),
                flush=True,
            )
        del train, valid
