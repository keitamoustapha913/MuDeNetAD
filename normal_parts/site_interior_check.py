"""Challenge the secondary contrast models with marks on healthy test images."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_exposure
from .data import load_normals, read
from .site_curved import Curved
from .site_furrow import Furrow
from .site_interior import Interior, centers
from .site_mixed import WIDTHS, Mixed


def probe(model, images):
    rng = np.random.default_rng(59)
    values = []
    for im in images:
        support = model.support
        locations = centers(im, support)
        if not locations:
            continue
        center = np.array(locations[rng.integers(len(locations))])
        angle = rng.uniform(0, 2 * np.pi)
        offset = np.rint(
            support.scale * 0.3 * np.array([np.cos(angle), np.sin(angle)])
        ).astype(int)
        altered = im.copy()
        truth = np.zeros(im.shape[:2], "uint8")
        results = []
        for point in (center + offset, center - offset):
            mark = np.zeros_like(truth)
            cv.circle(
                mark,
                tuple(point),
                round(support.scale * rng.uniform(0.06, 0.14)),
                1,
                -1,
            )
            truth |= mark
            altered[mark > 0] = im[mark > 0] * rng.uniform(0.1, 0.65)
            masks = model.options(altered, np.zeros_like(truth, bool))
            results.append(
                [2 * (m & truth).sum() / (m.sum() + truth.sum()) for m in masks]
            )
        values.append(results)
    return np.asarray(values).reshape(-1, 2, len(model.names))


def stroke_probe(model, images):
    """Draw a three-point bend at native resolution on a held-out component."""
    rng = np.random.default_rng(73)
    r = model.support.scale
    results = []
    for im in images:
        pts = centers(im, model.support)
        if not pts:
            continue
        center = pts[rng.integers(len(pts))]
        angle = rng.uniform(0, np.pi)
        axis = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-axis[1], axis[0]])
        tip = rng.uniform(0.35, 0.8) * r * axis
        bend = rng.uniform(-0.3, 0.3) * r * normal
        path = np.rint(center + np.stack([-tip, bend, tip])).astype("int32")
        mask = np.zeros(im.shape[:2], "uint8")
        cv.polylines(mask, [path], False, 1, round(r * rng.uniform(0.06, 0.24)))
        altered = im.copy()
        altered[mask > 0] = im[mask > 0] * rng.uniform(0.1, 0.65)
        out = model.options(altered, np.zeros(mask.shape, bool))
        results.append([2 * (m & mask).sum() / (m.sum() + mask.sum()) for m in out])
    return np.asarray(results).reshape(-1, len(model.names))


def counts(images, support, fill):
    return np.bincount([len(centers(im, support, fill)) for im in images])


def check(root, seed, curved=False, mixed=False, furrow=False):
    if furrow:
        curved = mixed = False
    curved = curved or mixed
    train, val = [
        load_normals(root / group / "good") for group in ("train", "validation")
    ]
    support = site_exposure.discover(
        site_exposure.fit(site_exposure.downsample(train), seed), train
    )
    inspector = Furrow if furrow else Curved if curved else Interior
    model = inspector.learn(support, train, val, seed)
    if model is None:
        print(root.name, seed, "no model")
        return
    if mixed:
        model = Mixed.learn(model, train, val, seed)
        print(
            root.name,
            seed,
            model.names,
            "selected widths",
            [WIDTHS[m.selected] for m in model.models],
        )
    else:
        print(root.name, seed, model.names, "limits", model.limits)
    if not curved:
        print("validation RMSE", model.validation_rmse)
    for fill in (False, True):
        print(
            "filled",
            fill,
            "count frequencies",
            counts(train, support, fill),
            counts(val, support, fill),
        )
    paths = sorted((root / "test/good").glob("*.png"))
    if curved or furrow:
        bends = stroke_probe(model, (read(p) for p in paths))
        if len(bends):
            print(
                "bends",
                len(bends),
                "hits",
                (bends > 0).sum(0),
                "mean Dice",
                bends.mean(0),
            )
    values = probe(model, (read(p) for p in paths))
    if len(values):
        print(
            "eligible",
            len(values),
            "of",
            len(paths),
            "hits",
            (values > 0).sum(0),
            "mean Dice",
            values.mean(0),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser.add_argument("--furrow", action="store_true")
    parser.add_argument("--curved", action="store_true")
    parser.add_argument("--mixed", action="store_true")
    args = parser.parse_args()
    for path in args.roots:
        for start in (42, 7):
            check(path, start, args.curved, args.mixed, args.furrow)
