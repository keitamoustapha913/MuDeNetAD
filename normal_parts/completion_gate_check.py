"""Evaluate hidden landmark prediction with and without whole-image translations."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .completion_gate import METHODS, CompletionGate, GatedCompletion, candidates
from .data import load_normals
from .layout_prediction import LayoutPrediction
from .role_camera_check import references, rmse, translate
from .role_completion import RoleCompletion, patch_radius, patches
from .role_vacancy_check import detect
from .set_completion import hide_one


def check(root, seed, rows=None):
    images = load_normals(root / "train/good")
    if rows is None:
        rows = detect(images, root, seed, groups=("good",))
    train = rows["train"][:, :-1, :2]
    radius = patch_radius(train, float(rows["radius"]), max(images.shape[1:3]))

    def crop(batch, points):
        return np.stack(
            [patches(im, p, radius) for im, p in zip(batch, points, strict=True)]
        )

    layout = LayoutPrediction.fit(train, seed)
    visual = RoleCompletion.fit(train, crop(images, train), seed)
    del images

    def observe(key, shifted):
        batch = load_normals(
            root / ("validation/good" if key == "val" else "test/good")
        )
        if shifted:
            batch = [
                translate(im, d)
                for im, d in zip(batch, rows[key + "_delta"], strict=True)
            ]
        points = rows[key + ("_shift" if shifted else "")][:, :-1, :2]
        visible, target = hide_one(points)
        prediction = visual.predict(visible, hide_one(crop(batch, points))[0])
        return points, visible, target, prediction

    def trial(shifted):
        val, visible, target, pred = observe("val", shifted)
        model = GatedCompletion.from_predictions(layout, visual, train, val, pred)
        prior = model.prior
        x = candidates(layout, prior.relative, visible, pred)
        selected = "visual" if prior.use_visual else prior.baseline["selected"]
        best = min(range(len(METHODS)), key=lambda i: rmse(x[:, i], target))
        fixed = CompletionGate.fit(x, target, adaptive=False)
        adaptive = model.gate
        good, visible, truth, pred = observe("good", shifted)
        z = candidates(layout, prior.relative, visible, pred)
        predictions = {
            "policy": z[:, METHODS.index(selected)],
            "single": z[:, best],
            "fixed": fixed.predict(z),
            "adaptive": adaptive.predict(z),
        }

        predictions["crossfit"] = predictions[model.selected]

        def score(y):
            return {k: rmse(v, y) for k, v in predictions.items()}

        result = {
            "deletions": len(truth),
            "validation": model.errors,
            "policy": selected,
            "single": METHODS[best],
            "detected": score(truth),
        }
        if shifted:
            ref = references(
                good, rows["good"][:, :-1, :2], rows["good_delta"]
            ).reshape(-1, 2)
            result["translated"] = score(ref)
        return result

    return {"original": trial(False), "shifted": trial(True)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: {str(s): check(r, s) for s in (42, 7)} for r in args.roots},
            allow_nan=False,
        )
    )
