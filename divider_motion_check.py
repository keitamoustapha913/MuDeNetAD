"""Refit divider positions and evaluate hidden healthy profiles and test outlines."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from divider_motion import DividerReview, fit_mixture, strips
from localization_metrics import load_mask
from normal_parts import grid_fragment, grid_instances
from normal_parts import site_divider_context as context
from normal_parts.data import load_normals, read
from normal_parts.live_grid import restore, shrink
from normal_parts.logical_scan_check import count
from normal_parts.role_vacancy_check import GROUPS
from normal_parts.scene_orientation import SceneOrientation


def held_error(views, options, weights):
    errors = []
    for j in range(views.shape[1]):
        hidden = np.arange(views.shape[1]) == j
        preds = np.stack([options(view, hidden)[:, j] for view in views])
        blend = np.einsum("i,nijk->njk", weights, preds)
        estimates = np.concatenate(
            [preds, blend[:, None], np.roll(blend, 1, axis=0)[:, None]], axis=1
        )
        errors.append(((estimates - views[:, None, j]) ** 2).mean((0, 2, 3)))
    return np.mean(errors, 0).tolist()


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
    decode, weights, options = fit_mixture(training, held[::2], seed)
    model = DividerReview(axes, cfg["limits"][2], regions, decode)
    orientation = SceneOrientation.fit(train)
    rows = {}
    seen = set()
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            key = group + "/" + path.stem
            seen.add(key)
            image, turn = orientation.align(read(path))
            weak, coarse = model.locate(image)
            if not weak.any() or int(coarse.sum()) != areas[key]:
                continue
            prior = restore(infer(shrink(image))[-1], image.shape[:2])
            if turn or not np.array_equal(prior, coarse):
                raise ValueError(f"Requires full scene verification for {key}")
            candidates = options(context.profiles(image, regions), weak)
            out = [
                prior,
                *[context.outline(prior.shape, regions, weak, v) for v in candidates],
                model.predict(image, prior),
            ]
            target = (
                load_mask(root, group, path, prior.shape)
                if group != "good"
                else np.zeros_like(prior)
            )
            rows[key] = [count(m, target) for m in out]
    if seen != areas.keys():
        raise ValueError("Incomplete photo set")
    return {
        "weights": weights.tolist(),
        "mse": held_error(held[1::2], options, weights),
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
