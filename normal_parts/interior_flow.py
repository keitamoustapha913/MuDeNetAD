"""Model normal texture across a learned region, then search its interior."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import change_regions, surface_choice
from . import site_item_density as density
from .data import load_normals, read
from .edge_search import outlines
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS
from .surface_coherence import region


def depth(image):
    saturation = cv.cvtColor(image, cv.COLOR_BGR2HSV)[:, :, 1]
    _, support = cv.threshold(saturation, 0, 1, cv.THRESH_OTSU)
    filled = cv.morphologyEx(support, cv.MORPH_CLOSE, np.ones((13, 13), "B"))
    return cv.distanceTransform(filled, cv.DIST_L2, 5)


def border_distance(mask):
    y, x = np.indices(mask.shape)
    h, w = mask.shape
    return np.minimum.reduce([y, x, h - 1 - y, w - 1 - x])


def interior(image, mask, margin=22, *, guard=True):
    distance = depth(image)
    border = border_distance(mask)
    return mask & (distance > margin) & ((border >= margin) if guard else True)


def features(im):
    return density.descriptors(im)[::3, ::3].copy()


@torch.no_grad()
def response(image, mask, models, *, guard=True):
    selected = interior(image, mask, guard=guard)[::3, ::3]
    values = torch.from_numpy(features(image)[selected])
    maps = []
    for net, mu, sd in models:
        field = np.zeros(selected.shape, "f")
        if len(values):
            field[selected] = net((values - mu) / sd).numpy()
        maps.append(cv.blur(field, (11, 11)))
    return np.stack(maps)


def fit_density(train):
    masks = change_regions.stable(train)
    i, _, _ = surface_choice.choose(train, masks, 42)
    if i is None:
        return None
    mask = masks[i]
    crop = region(mask)
    inside = mask[crop][::3, ::3]
    bank = np.concatenate([features(im[crop])[inside] for im in train[::3]])
    return mask, [density.fit(bank, s) for s in SEEDS]


def learn(root, *, guard=True):
    fitted = fit_density(load_normals(root / "train/good"))
    if fitted is None:
        return None
    mask, models = fitted
    crop = region(mask)

    def fields(im):
        return response(im[crop], mask[crop], models, guard=guard)

    limits = np.max(
        [
            fields(read(p)).max((1, 2))
            for p in sorted(root.glob("validation/good/*.png"))
        ],
        axis=0,
    )
    if not np.isfinite(limits).all() or limits.min() <= 0:
        return None
    return mask, fields, limits


def proposals(image, trained):
    mask, fields, limits = trained
    ratios = fields(image) / limits[:, None, None]
    joint = ratios.min(0)
    peaks = [*ratios.max((1, 2)).tolist(), float(joint.max())]
    candidates = []
    if peaks[-1] > 1:
        crop = region(mask)
        for part in outlines(joint, mask[crop]):
            out = np.zeros_like(mask, bool)
            out[crop] = part
            candidates.append(out)
    return peaks, candidates


def inspector(root):
    trained = learn(root)

    def predict(image, previous):
        if trained is None or previous.any():
            return previous
        _, masks = proposals(image, trained)
        return masks[-1] if masks else previous

    return predict


def record(root, *, guard=True):
    trained = learn(root, guard=guard)
    if trained is None:
        return None
    mask, _, limits = trained
    test = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            peaks, masks = proposals(read(path), trained)
            areas = []
            if masks:
                truth = (
                    np.zeros_like(mask, bool)
                    if group == "good"
                    else load_mask(root, group, path, mask.shape)
                )
                areas = [count(m, truth) for m in masks]
            test[group + "/" + path.stem] = [peaks, areas]
    return {"limits": limits.tolist(), "test": test}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--allow-border", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r, guard=not args.allow_border) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
