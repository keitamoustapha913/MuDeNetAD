"""Reconsider a length violation when the apparent endpoint has a damaged surface."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree

from .compact_completion import CompactScan
from .mobile_finish import MobileFinish
from .texture_residual import support


def colors(image):
    return cv.blur(image.astype("f"), (17, 17))


def palette(images, masks):
    points = np.vstack(
        [
            colors(im)[::5, ::5][mask[::5, ::5] > 0]
            for im, mask in zip(images, masks, strict=True)
        ]
    )
    return cKDTree(points) if len(points) else None


def novelty(tree, image, mask):
    if not mask.any():
        return {"mean": 0.0, "quartile": 0.0}
    distances = tree.query(colors(image)[mask])[0]
    return {
        "mean": float(distances.mean()),
        "quartile": float(np.quantile(distances, 0.75)),
    }


def length_only(before, result):
    return (
        not result["extended"].any()
        and result["length"].any()
        and np.array_equal(result["ranked"], result["length"])
        and np.array_equal(before, result["length"])
    )


def decisions(before, patch, scores, limits):
    outputs = {"prior": before, "unfiltered": patch}
    for key in ("mean", "quartile"):
        outputs[key] = patch if scores[key] > limits[key] else before
    return outputs


@dataclass
class LengthSurface:
    prior: CompactScan
    finish: MobileFinish | None = None
    tree: cKDTree | None = None
    limits: dict | None = None

    @property
    def scale_scan(self):
        return self.prior.prior.prior

    @property
    def logical(self):
        return self.scale_scan.prior.scan

    @classmethod
    def learn(cls, train, val, seed=42):
        model = cls(CompactScan.learn(train, val, seed))
        if model.prior.prior.texture is None:
            return model
        logic = model.logical
        masks = np.stack(
            [
                support(
                    im,
                    np.column_stack(logic.detector.locate(im)),
                    logic.base.length,
                    local=True,
                ).astype("uint8")
                for im in train
            ]
        )
        model.tree = palette(train, masks)
        if model.tree is None:
            return model
        with torch.random.fork_rng(devices=[]):
            model.finish = MobileFinish.learn(
                train, masks, model.prior.prior.texture.interior, val, seed
            )
        if model.finish is not None:
            model.limits = {"finish": model.finish.limit, "mean": 0.0, "quartile": 0.0}
            for im in val:
                _, patch = model.finish.score(im)
                scores = model.appearance(
                    im, patch, np.column_stack(logic.detector.locate(im))
                )
                for key, value in scores.items():
                    model.limits[key] = max(model.limits[key], value)
        return model

    def appearance(self, image, patch, row):
        component = support(image, row, self.logical.base.length, local=True)
        return novelty(self.tree, image, component & patch)

    def masks(self, image):
        before = self.prior.predict(image)
        unchanged = dict.fromkeys(("prior", "unfiltered", "mean", "quartile"), before)
        if self.finish is None or not before.any():
            return unchanged, None
        score, patch = self.finish.score(image)
        if score <= self.finish.limit or not patch.any():
            return unchanged, None
        logic = self.logical
        row = np.column_stack(logic.detector.locate(image))
        if not length_only(before, logic.base.masks(image, row)):
            return unchanged, None
        scores = self.appearance(image, patch, row)
        return decisions(before, patch, scores, self.limits), {
            "finish": score,
            **scores,
        }

    def predict(self, image):
        return self.masks(image)[0]["quartile"]
