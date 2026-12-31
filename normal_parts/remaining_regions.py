"""Fit normal texture models to recurring regions skipped by surface selection."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from localization_metrics import load_mask

from . import change_regions, interior_flow, surface_choice
from . import site_item_density as density
from .data import load_normals, read
from .edge_search import outlines
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS
from .surface_coherence import region


def histogram(images, mask):
    h = np.zeros((64,) * 3, "f")
    inside = mask.astype("B")
    for image in images:
        h += cv.calcHist([image], [0, 1, 2], inside, [64] * 3, [0, 256] * 3)
    return gaussian_filter(h, 1.0)


def outline(image, rough, hist, floor):
    rare = -np.log(hist[tuple((image // 4).transpose(2, 0, 1))] + floor)
    score = cv.blur(rare, (3, 3))
    zone = cv.dilate(
        rough.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (49, 49))
    )
    z = cv.normalize(score, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U, mask=zone)
    level = cv.threshold(z[zone > 0], 0, 1, cv.THRESH_OTSU)[0]
    selected = cv.morphologyEx(
        (z > level).astype("B"), cv.MORPH_CLOSE, np.ones((5, 5), "B")
    )
    _, lab = cv.connectedComponents(selected)
    votes = np.bincount(lab[rough])
    votes[0] = 0
    return lab == votes.argmax() if votes.max() else rough


@torch.no_grad()
def response(im, inside, models):
    values = torch.from_numpy(interior_flow.features(im)[inside])
    maps = []
    for net, mu, sd in models:
        field = np.zeros(inside.shape, "f")
        field[inside] = net((values - mu) / sd).numpy()
        maps.append(cv.blur(field, (11, 11)))
    return np.stack(maps)


def fit(train, validation, mask):
    crop = region(mask)
    inside = mask[crop][::3, ::3]
    if not inside.any():
        return None
    bank = np.concatenate([interior_flow.features(im[crop])[inside] for im in train])
    models = [density.fit(bank, s) for s in SEEDS]
    hist = histogram(train, mask)

    def fields(im):
        return response(im[crop], inside, models)

    limits = np.max([fields(im).max((1, 2)) for im in validation], axis=0)
    if not np.isfinite(limits).all() or limits.min() <= 0:
        return None
    return mask, fields, limits, hist, len(train)


def learn(root, *, include_single=False):
    train = load_normals(root / "train/good")
    masks = change_regions.stable(train)
    winner, _, _ = surface_choice.choose(train, masks, 42)
    if winner is None and not include_single:
        return []
    validation = load_normals(root / "validation/good")
    return [
        result
        for i, m in enumerate(masks)
        if i != winner and (result := fit(train[::3], validation, m)) is not None
    ]


def proposals(image, trained):
    best = 1.0
    chosen = None
    for mask, fields, limits, hist, n in trained:
        joint = (fields(image) / limits[:, None, None]).min(0)
        if joint.max() > best:
            chosen = mask, hist, joint, n
            best = float(joint.max())
    if chosen is None:
        return None
    mask, hist, joint, n = chosen
    crop = region(mask)
    rough = np.zeros_like(mask, bool)
    rough[crop] = list(outlines(joint, mask[crop]))[-1]
    masks = [rough]
    for floor in (1.0e-5, n):
        refined = np.zeros_like(rough)
        refined[crop] = outline(image[crop], rough[crop], hist, floor)
        masks.append(refined)
    return best, masks


def local(previous, rough, color):
    """Keep earlier compartment-scale warnings when local masks are much smaller."""
    return previous <= 2 * max(rough, color)


def inspector(root):
    return predictor(learn(root))


def predictor(trained):

    def predict(image, previous):
        proposal = proposals(image, trained)
        if proposal is None:
            return previous
        _, (rough, _, color) = proposal
        if local(previous.sum(), rough.sum(), color.sum()):
            return color
        return previous

    return predict


def record(root, *, include_single=False):
    return collect(root, learn(root, include_single=include_single))


def collect(root, trained):
    if not trained:
        return None
    test = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            result = proposals(read(path), trained)
            if result is None:
                continue
            peak, masks = result
            truth = (
                np.zeros_like(masks[0])
                if group == "good"
                else load_mask(root, group, path, masks[0].shape)
            )
            test[group + "/" + path.stem] = [peak, *[count(m, truth) for m in masks]]
    return {"limits": [v[2].tolist() for v in trained], "test": test}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--include-single", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r, include_single=args.include_single) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
